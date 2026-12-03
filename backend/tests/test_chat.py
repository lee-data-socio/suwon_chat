"""대화 루프를 가짜 대화 모델로 돌려 본다. 실제 API는 부르지 않는다.

가짜 모델은 LangChain 채팅 모델처럼 bind_tools·astream을 받는다. 받은 요청은 실제 ChatAnthropic이 만드는
요청 본문(API에 나갈 그대로)으로 바꿔 `calls`에 남긴다.
"""
import asyncio
import json
import os
from unittest import mock

from langchain_core.messages import AIMessageChunk

from suwon_chat import chat
from suwon_chat.chat import run_chat, system_prompt, tools


def _real_model():
    with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test"}):
        return chat.chat_model()


class _Bound:
    def __init__(self, fake, tools, kwargs):
        self.fake, self.tools, self.kwargs = fake, tools, kwargs

    def astream(self, messages):
        return self.fake._stream(messages, self.tools, self.kwargs)


class FakeClient:
    """미리 정한 차례대로 응답한다. 받은 요청은 `calls`에 API 요청 본문으로 남긴다."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = []
        self.real = _real_model()

    def bind_tools(self, tools, **kwargs):
        return _Bound(self, tools, kwargs)

    def astream(self, messages):
        return self._stream(messages, None, {})

    async def _stream(self, messages, tools, kwargs):
        bound = self.real.bind_tools(tools, **kwargs).kwargs if tools is not None else {}
        payload = self.real._get_request_payload(list(messages), **bound)
        self.calls.append(json.loads(json.dumps(payload, ensure_ascii=False, default=str)))
        turn = self.turns.pop(0)
        yield AIMessageChunk(content=[{"type": "thinking", "thinking": "", "signature": "sig", "index": 0}])
        for text in turn.get("text", []):
            yield AIMessageChunk(content=[{"type": "text", "text": text, "index": 1}])
        for i, (name, args) in enumerate(turn.get("tools", [])):
            yield AIMessageChunk(content=[{"type": "tool_use", "id": f"tu_{i}", "name": name, "input": {}, "index": 2 + i}],
                                 tool_call_chunks=[{"name": name, "args": json.dumps(args, ensure_ascii=False),
                                                    "id": f"tu_{i}", "index": 2 + i}])
        yield AIMessageChunk(content=[], response_metadata={"stop_reason": turn.get("stop", "end_turn")})


def tool_result(call, i=0):
    """요청의 마지막 메시지에 든 i번째 도구 결과 블록."""
    return [b for b in call["messages"][-1]["content"] if b["type"] == "tool_result"][i]


def result_json(call, i=0):
    content = tool_result(call, i)["content"]
    if isinstance(content, list):
        content = "".join(b["text"] for b in content if b["type"] == "text")
    return json.loads(content)


def collect(client, service, history, panel=None, reports=None, grounding="full", concepts=None, flow=False):
    """루프가 내놓은 이벤트. 메시지 흐름(flow)은 끝에 한 번 붙는 요약이라 따로 볼 때만 남긴다."""
    async def go():
        return [e async for e in run_chat(client, service, history, panel, reports, grounding, concepts)]
    events = asyncio.run(go())
    return events if flow else [e for e in events if e[0] != "flow"]


def test_message_flow_lists_the_langchain_messages_in_order(service):
    args = {"qkey": "q189_W2025", "attribute": "TENURE", "adapter": "exp1"}
    client = FakeClient([
        {"text": ["먼저 문항을 찾겠습니다."], "tools": [("search_questions", {"query": "월세 형편"})], "stop": "tool_use"},
        {"tools": [("get_prediction", args), ("get_prediction", {**args, "qkey": "없는 문항"})], "stop": "tool_use"},
        {"text": ["월세는 ", "낮게 봅니다."]},
    ])
    history = [{"role": "user", "content": "앞 질문"}, {"role": "assistant", "content": "앞 답변"},
               {"role": "user", "content": "월세 사는 사람들은 형편을 어떻게 느낄까?"}]
    events = collect(client, service, history, panel=args, flow=True)
    assert [e for e, _ in events][-2:] == ["flow", "done"]
    flow = dict(events)["flow"]["messages"]
    assert [m["type"] for m in flow] == ["SystemMessage", "history", "HumanMessage", "AIMessage", "ToolMessage",
                                         "AIMessage", "ToolMessage", "ToolMessage", "AIMessage"]
    system, history_, human, first, found, second, ok, bad, final = flow
    assert system["chars"] > 1000 and history_["count"] == 2
    assert human["text"] == "월세 사는 사람들은 형편을 어떻게 느낄까?" and human["screen"] is True   # 화면 상태가 함께 갔다
    assert first["turn"] == 1 and first["text"] == "먼저 문항을 찾겠습니다." and first["thinking"] is True
    assert first["tool_calls"] == [{"id": "tu_0", "name": "search_questions", "args": {"query": "월세 형편"}}]
    assert found["tool_call_id"] == "tu_0" and found["name"] == "search_questions" and found["status"] == "success"
    assert [c["name"] for c in second["tool_calls"]] == ["get_prediction", "get_prediction"]
    assert ok["status"] == "success" and bad["status"] == "error" and bad["name"] == "get_prediction"
    assert final["turn"] == 3 and final["tool_calls"] == [] and final["stop_reason"] == "end_turn"
    assert final["chars"] == len("월세는 낮게 봅니다.")


def test_message_flow_hides_question_keys(service):
    client = FakeClient([{"text": ["q189_W2025 문항을 봤습니다."]}])
    flow = dict(collect(client, service, [{"role": "user", "content": "q189 보여 줘"}], flow=True))["flow"]["messages"]
    assert all("q189" not in json.dumps(m, ensure_ascii=False) for m in flow if m["type"] != "AIMessage" or not m["tool_calls"])


def test_prediction_goes_to_panel_and_brief_goes_to_model(service):
    args = {"qkey": "q189_W2025", "attribute": "TENURE", "adapter": "exp1"}
    client = FakeClient([
        {"tools": [("get_prediction", args)], "stop": "tool_use"},
        {"text": ["자가 집단이 ", "가장 높습니다."]},
    ])
    events = collect(client, service, [{"role": "user", "content": "점유형태별로 보여 줘"}])
    assert [e for e, _ in events] == ["step", "panel", "step", "text", "text", "done"]

    panel = dict(events)["panel"]
    assert panel["state"] == args
    assert panel["compare"] == "actual"
    assert panel["prediction"] == service.prediction(**args)        # 차트 자료는 서비스가 만든 그대로 간다

    # 두 번째 요청: 모델에는 요약이 도구 결과로 돌아가고, 사고 블록이 든 응답이 그대로 붙는다
    second = client.calls[1]["messages"]
    assert second[-2]["role"] == "assistant" and second[-2]["content"][0]["type"] == "thinking"
    result = tool_result(client.calls[1])
    assert result["tool_use_id"] == "tu_0"
    assert result_json(client.calls[1]) == service.prediction_brief(**args)


def test_request_uses_configured_model_and_auto_tool_choice(service, monkeypatch):
    monkeypatch.setattr(chat.config, "CHAT_MODEL", "claude-test-model")
    monkeypatch.setattr(chat.config, "CHAT_EFFORT", "medium")
    client = FakeClient([{"text": ["네."]}])
    collect(client, service, [{"role": "user", "content": "안녕"}])
    call = client.calls[0]
    assert call["model"] == "claude-test-model"
    assert call["output_config"] == {"effort": "medium"}
    assert call["tool_choice"] == {"type": "auto"}
    assert call["thinking"] == {"type": "adaptive"}
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert all(t["strict"] and t["input_schema"]["additionalProperties"] is False for t in call["tools"])


def test_panel_state_is_attached_to_last_user_message_only(service):
    client = FakeClient([{"text": ["네."]}])
    history = [{"role": "user", "content": "첫 질문"}, {"role": "assistant", "content": "첫 답"},
               {"role": "user", "content": "속성을 연령으로 바꿔 줘"}]
    collect(client, service, history, {"qkey": "q189_W2025", "attribute": "TENURE", "adapter": "exp1"})
    sent = client.calls[0]["messages"]
    assert sent[0] == {"role": "user", "content": "첫 질문"}
    assert sent[1] == {"role": "assistant", "content": "첫 답"}
    assert sent[2]["content"][0]["text"] == "속성을 연령으로 바꿔 줘"
    state = sent[2]["content"][1]["text"]
    assert "qkey=q189_W2025" in state and "attribute=TENURE" in state
    assert "점유형태" in state and "전체 학습 어댑터" in state and "경제·사회적 위치" in state


def test_bad_tool_input_is_returned_as_error_and_loop_continues(service):
    client = FakeClient([
        {"tools": [("get_prediction", {"qkey": "q999_W2025", "attribute": "AGE", "adapter": "exp1"})], "stop": "tool_use"},
        {"text": ["그 문항은 없습니다."]},
    ])
    events = collect(client, service, [{"role": "user", "content": "q999 보여 줘"}])
    assert [e for e, _ in events] == ["step", "step", "text", "done"]         # 패널은 바뀌지 않는다
    assert tool_result(client.calls[1])["is_error"] is True


def test_search_tool_returns_candidates_without_touching_panel(service):
    client = FakeClient([
        {"tools": [("search_questions", {"query": "버스 인프라"})], "stop": "tool_use"},
        {"text": ["찾았습니다."]},
    ])
    events = collect(client, service, [{"role": "user", "content": "버스 문항 찾아 줘"}])
    assert "panel" not in [e for e, _ in events]
    result = result_json(client.calls[1])
    assert result["결과"][0]["qkey"] == "q51_1_W2025"


def test_refusal_is_reported_and_no_tool_runs(service):
    client = FakeClient([{"tools": [("get_prediction", {})], "stop": "refusal"}])
    events = collect(client, service, [{"role": "user", "content": "..."}])
    assert [e for e, _ in events] == ["error"]
    assert events[0][1]["code"] == "refusal"


def test_truncated_tool_call_is_not_executed(service):
    args = {"qkey": "q189_W2025", "attribute": "TENURE", "adapter": "exp1"}
    client = FakeClient([{"tools": [("get_prediction", args)], "stop": "max_tokens"}])
    events = collect(client, service, [{"role": "user", "content": "..."}])
    assert [e for e, _ in events] == ["error"] and events[0][1]["code"] == "max_tokens"


def test_loop_stops_after_too_many_tool_turns(service):
    turn = {"tools": [("search_questions", {"query": "버스"})], "stop": "tool_use"}
    client = FakeClient([turn] * (chat.MAX_TURNS + 1))
    events = collect(client, service, [{"role": "user", "content": "..."}])
    assert events[-1][0] == "error" and events[-1][1]["code"] == "too_many_turns"
    assert len(client.calls) == chat.MAX_TURNS


def test_system_prompt_lists_every_question_and_the_limits(service):
    prompt = system_prompt(service)
    # 문항 목록은 주지 않는다. 문항은 search_questions로 찾는다 (로컬 모델은 목록 전체를 받아 판단하기 어렵다)
    named = [q.qkey for q in service.store.target_questions if q.qkey in prompt]
    assert len(named) <= 4          # 문항 제외 어댑터가 뺀 문항만 이름이 나온다
    assert "먼저 `search_questions`로 찾고" in prompt and "질문을 어떻게 이해했나" in prompt
    for phrase in ["교차 집단", "연도에 따른 변화", "새 문항", "모델의 이유는 지어내지 않는다", "집단 사이의 차이를 과장하지 않는다",
                   "표본이 적은 집단", "전체 학습 어댑터", "지난_조사_평균", "예측에 쓴 근거가 아니다", "수원서베이로 학습한 AI"]:
        assert phrase in prompt


def test_tool_enums_cover_all_attributes_and_adapters(service):
    props = {t["name"]: t for t in tools(service)}["get_prediction"]["input_schema"]["properties"]
    assert set(props["attribute"]["enum"]) == set(service.store.groups)
    assert props["adapter"]["enum"] == ["exp1", "exp2", "exp3"]


def test_text_before_and_after_a_tool_call_is_separated_by_a_paragraph_break(service):
    args = {"qkey": "q189_W2025", "attribute": "SEX", "adapter": "exp1"}
    client = FakeClient([
        {"text": ["교차 집단은 예측하지 못합니다."], "tools": [("get_prediction", args)], "stop": "tool_use"},
        {"text": ["성별로 ", "보면 이렇습니다."]},
    ])
    events = collect(client, service, [{"role": "user", "content": "30대 여성은?"}])
    text = "".join(d["delta"] for e, d in events if e == "text")
    assert text == "교차 집단은 예측하지 못합니다.\n\n성별로 보면 이렇습니다."


def test_history_is_cleaned_before_it_reaches_the_api():
    from suwon_chat.chat import HISTORY_MESSAGES, MESSAGE_CHARS, normalize_history
    history = [{"role": "assistant", "content": "안녕하세요. 무엇을 볼까요?"},     # 화면의 인사말
               {"role": "user", "content": "첫 질문"}, {"role": "assistant", "content": "   "},
               {"role": "assistant", "content": "답" * (MESSAGE_CHARS + 50)}, {"role": "user", "content": " 둘째 질문 "}]
    out = normalize_history(history)
    assert [m["role"] for m in out] == ["user", "assistant", "user"]        # 인사말과 빈 메시지는 빠진다
    assert len(out[1]["content"]) == MESSAGE_CHARS and out[2]["content"] == "둘째 질문"

    long = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(101)]
    out = normalize_history(long)
    assert len(out) <= HISTORY_MESSAGES and out[0]["role"] == "user" and out[-1]["content"] == "m100"


def test_greeting_first_history_is_sent_starting_with_user(service):
    client = FakeClient([{"text": ["네."]}])
    collect(client, service, [{"role": "assistant", "content": "안녕하세요"}, {"role": "user", "content": "질문"}])
    assert [m["role"] for m in client.calls[0]["messages"]] == ["user"]


def test_blank_question_is_rejected_without_calling_the_api(service):
    client = FakeClient([])
    events = collect(client, service, [{"role": "user", "content": "   "}])
    assert [e for e, _ in events] == ["error"] and client.calls == []


def test_unexpected_tool_failure_does_not_break_the_stream(service, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("예상하지 못한 실패")
    monkeypatch.setattr(service, "prediction_brief", boom)
    args = {"qkey": "q189_W2025", "attribute": "TENURE", "adapter": "exp1"}
    client = FakeClient([{"tools": [("get_prediction", args)], "stop": "tool_use"}, {"text": ["지금은 가져올 수 없습니다."]}])
    events = collect(client, service, [{"role": "user", "content": "보여 줘"}])
    assert [e for e, _ in events] == ["step", "step", "text", "done"]
    assert tool_result(client.calls[1])["is_error"] is True


def test_truncated_text_answer_says_so(service):
    client = FakeClient([{"text": ["길게 쓰다가"], "stop": "max_tokens"}])
    events = collect(client, service, [{"role": "user", "content": "..."}])
    text = "".join(d["delta"] for e, d in events if e == "text")
    assert text.startswith("길게 쓰다가") and "끊겼습니다" in text
    assert events[-1] == ("done", {"stop_reason": "max_tokens"})


def test_question_key_is_restricted_to_the_catalogue(service):
    props = {t["name"]: t for t in tools(service)}["get_prediction"]["input_schema"]["properties"]
    assert len(props["qkey"]["enum"]) == 113 and "q189_W2025" in props["qkey"]["enum"]


def test_consecutive_messages_from_the_same_side_are_merged():
    from suwon_chat.chat import normalize_history
    # 첫 질문의 답변이 오류로 끝나 비어 있으면 사용자 메시지가 연달아 온다
    out = normalize_history([{"role": "user", "content": "첫 질문"}, {"role": "assistant", "content": ""},
                             {"role": "user", "content": "둘째 질문"}])
    assert out == [{"role": "user", "content": "첫 질문\n\n둘째 질문"}]


def _compare_for(service, args):
    client = FakeClient([{"tools": [("get_prediction", args)], "stop": "tool_use"}, {"text": ["네."]}])
    return dict(collect(client, service, [{"role": "user", "content": "보여 줘"}]))["panel"]["compare"]


def test_compare_choice_is_passed_to_the_panel_when_it_makes_sense(service):
    base = {"qkey": "q132_1_W2025", "attribute": "TENURE"}
    assert _compare_for(service, {**base, "adapter": "exp1", "compare": "last_year"}) == "last_year"
    assert _compare_for(service, {**base, "adapter": "exp1", "compare": "zero_shot"}) == "zero_shot"
    assert _compare_for(service, {**base, "adapter": "exp2", "compare": "reference"}) == "reference"
    # 전체 학습 어댑터를 자기 자신과 견줄 수는 없다
    assert _compare_for(service, {**base, "adapter": "exp1", "compare": "reference"}) == "actual"
    # 고르지 않으면 빼고 학습한 어댑터는 전체 학습 어댑터와 견준다
    assert _compare_for(service, {**base, "adapter": "exp3"}) == "reference"
    # 작년에 같은 문항이 없으면 작년 비교를 켜지 않는다
    no_history = {"qkey": "q74_W2025", "attribute": "SEX", "adapter": "exp1", "compare": "last_year"}
    assert _compare_for(service, no_history) == "actual"


def test_question_keys_are_removed_from_the_answer_text(service):
    """문항 키가 답변에 새어 나오면 글이 나가기 전에 지운다. 조각 사이에 걸쳐 와도 지운다."""
    from suwon_chat.chat import KeyFilter
    def run(chunks):
        f = KeyFilter()
        return "".join(f.feed(c) for c in chunks) + f.flush()
    assert run(["일자리 지원 문항(q132_1)을 점유형태별로 봤습니다."]) == "일자리 지원 문항을 점유형태별로 봤습니다."
    assert run(["자부심 문항(q1", "38_W2025)을 보면"]) == "자부심 문항을 보면"
    assert run(["문항 ", "q189", " 은 0~10점입니다. 평균 5.47점, 7점 척도"]) == "문항 은 0~10점입니다. 평균 5.47점, 7점 척도"
    assert run(["오차는 0.36점(WD 0.036)입니다.", " 2024년 5.8점"]) == "오차는 0.36점(WD 0.036)입니다. 2024년 5.8점"      # 숫자와 괄호는 건드리지 않는다
    assert run(["Q4_K_M, exp1, quality"]) == "Q4_K_M, exp1, quality"
    client = FakeClient([{"text": ["경제·사회적 위치 문항(q189", "_W2025)을 봤습니다."]}])
    events = collect(client, service, [{"role": "user", "content": "보여 줘"}])
    assert "".join(d["delta"] for e, d in events if e == "text") == "경제·사회적 위치 문항을 봤습니다."


# ---- 근거 단계: 같은 대화 모델에 근거를 얼마나 주느냐만 바꾼다 ----------------------------
PANEL = {"qkey": "q189_W2025", "attribute": "TENURE", "adapter": "exp1"}


def test_general_level_gets_only_the_question(service, report_index):
    client = FakeClient([{"text": ["일반적으로 자가 거주자가 높게 답하는 경향이 있습니다."]}])
    history = [{"role": "user", "content": "점유형태별로 경제·사회적 위치를 어떻게 답할지 예측해 줘"}]
    events = collect(client, service, history, PANEL, report_index, grounding="none")
    assert [e for e, _ in events] == ["text", "done"]
    call = client.calls[0]
    assert "tools" not in call and "tool_choice" not in call
    assert call["system"] == chat.GENERAL_PROMPT
    # 화면 상태(문항 문구, qkey)도, 문항 목록도 넘어가지 않는다
    assert call["messages"] == history
    assert "q189" not in json.dumps(call, ensure_ascii=False, default=str)


def test_data_level_has_predictions_but_no_documents(service, report_index):
    args = {**PANEL, "compare": "actual"}
    client = FakeClient([{"tools": [("get_prediction", args)], "stop": "tool_use"}, {"text": ["네."]}])
    events = collect(client, service, [{"role": "user", "content": "보여 줘"}], None, report_index, grounding="data")
    assert [e for e, _ in events] == ["step", "panel", "step", "text", "done"]          # context 이벤트가 없다
    first = client.calls[0]
    assert "search_reports" not in [t["name"] for t in first["tools"]]
    assert chat.REPORTS_WITHHELD in first["system"][0]["text"]
    brief = result_json(client.calls[1])
    assert "참고_문서" not in brief


def test_full_level_attaches_documents(service, report_index):
    args = {**PANEL, "compare": "actual"}
    client = FakeClient([{"tools": [("get_prediction", args)], "stop": "tool_use"}, {"text": ["네."]}])
    events = collect(client, service, [{"role": "user", "content": "보여 줘"}], None, report_index)
    assert "context" in [e for e, _ in events]
    assert "search_reports" in [t["name"] for t in client.calls[0]["tools"]]
    assert "참고_문서" in result_json(client.calls[1])


def test_unknown_level_is_rejected_without_calling_the_api(service):
    client = FakeClient([])
    events = collect(client, service, [{"role": "user", "content": "질문"}], grounding="anything")
    assert [e for e, _ in events] == ["error"] and client.calls == []



# ---- 문항 찾기: full은 개념 사전, data는 단어 검색 ------------------------------------------
def _search_result(service, report_index, concept_index, grounding):
    client = FakeClient([{"tools": [("search_questions", {"query": "월세 사는 사람들 형편 살림살이"})], "stop": "tool_use"},
                         {"text": ["네."]}])
    collect(client, service, [{"role": "user", "content": "월세 사는 사람들 형편 어때?"}], None, report_index,
            grounding, concept_index)
    tool = next(t for t in client.calls[0]["tools"] if t["name"] == "search_questions")
    return tool, result_json(client.calls[1])


def test_full_level_finds_questions_with_the_concept_dictionary(service, report_index, concept_index):
    tool, result = _search_result(service, report_index, concept_index, "full")
    assert "개념 사전" in tool["description"]
    assert all("개념" in r and "정의" in r for r in result["결과"])
    assert {"q189_W2025", "q121_2_W2025"} & {r["qkey"] for r in result["결과"]}     # 형편·살림살이를 일상 표현으로 둔 문항


def test_data_level_finds_questions_by_words_only(service, report_index, concept_index):
    tool, result = _search_result(service, report_index, concept_index, "data")
    assert "글자 그대로" in tool["description"]
    assert all("개념" not in r for r in result["결과"])


def test_agent_steps_show_each_tool_call_its_input_and_result(service, report_index, concept_index):
    """화면의 '에이전트 작업 과정': 대화 LLM이 고른 도구, 사람이 읽는 입력, 결과 요약이 차례대로 온다."""
    q = "월세 사는 사람들 형편 어때?"
    client = FakeClient([{"tools": [("search_questions", {"query": q})], "stop": "tool_use"},
                         {"tools": [("get_prediction", {**PANEL, "compare": "actual"})], "stop": "tool_use"},
                         {"text": ["네."]}])
    events = collect(client, service, [{"role": "user", "content": q}], None, report_index, "full", concept_index)
    steps = [d for e, d in events if e == "step"]
    assert [(s["phase"], s.get("turn")) for s in steps] == [("start", 1), ("end", None), ("start", 2), ("end", None)]
    search, found, predict, predicted = steps
    assert search["label"] == "문항 검색(RAG)" and search["input"] == [["검색어", q]] and search["raw"] == {"query": q}
    assert found["id"] == search["id"] and found["ok"] and isinstance(found["ms"], int)
    assert "개념 사전" in found["summary"] and found["candidates"] and found["candidates"][0]["concept"]
    scores = [c["score"] for c in found["candidates"]]                  # 후보마다 질문과의 코사인 유사도, 가까운 순
    assert all(isinstance(x, float) for x in scores) and scores == sorted(scores, reverse=True)
    assert "trace" not in [e for e, _ in events]                        # 유사도는 작업 과정에만, 따로 이벤트로 나가지 않는다
    sent = json.loads(client.calls[1]["messages"][-1]["content"][0]["content"])
    assert "score" not in str(sent) and "유사도" not in str(sent)        # 대화 LLM이 받는 결과는 그대로다
    assert predict["label"] == "응답 분포 예측"
    assert ["속성", "점유형태"] in predict["input"] and ["어댑터", "전체 학습 어댑터"] in predict["input"]
    assert "q189" not in str(predict["input"])                          # 문항 키가 아니라 문구로 보인다
    assert predicted["ok"] and "점유형태별" in predicted["summary"]
    assert [e for e, _ in events].index("panel") < [e for e, _ in events].index("done")


def test_agent_step_of_a_failed_tool_is_marked(service):
    args = {"qkey": "q189_W2025", "attribute": "TENURE", "group_a": "자가", "group_b": "자가", "adapter": "exp1"}
    client = FakeClient([{"tools": [("compare_groups", args)], "stop": "tool_use"}, {"text": ["네."]}])
    events = collect(client, service, [{"role": "user", "content": "자가와 자가를 견줘 줘"}])
    end = next(d for e, d in events if e == "step" and d["phase"] == "end")
    assert end["ok"] is False and end["summary"].startswith("실패")


def test_agent_step_summarises_the_compare_verdict(service):
    args = {"qkey": "q189_W2025", "attribute": "TENURE", "group_a": "자가", "group_b": "월세 및 사글세", "adapter": "exp1"}
    client = FakeClient([{"tools": [("compare_groups", args)], "stop": "tool_use"}, {"text": ["네."]}])
    events = collect(client, service, [{"role": "user", "content": "자가와 월세가 다르나?"}])
    end = next(d for e, d in events if e == "step" and d["phase"] == "end")
    assert end["ok"] and "자가 vs 월세 및 사글세" in end["summary"] and "예측 오차" in end["summary"]


# ---- 발표의 도구 표와 같은 도구 6개 -----------------------------------------------------
def test_all_six_tools_of_the_talk_are_offered(service, report_index, concept_index):
    """수치 산출(응답 분포 예측·신규 문항 예측·집단 비교·전체 집단 탐색) + 근거 검색(문항 검색·근거 문서 검색)"""
    names = {t["name"] for t in tools(service, report_index, concept_index)}
    expected = {"get_prediction", "compare_groups", "explore_groups", "search_questions", "search_reports"}
    if service.can_predict_new():
        expected.add("predict_new_question")
    assert names == expected


def test_compare_groups_returns_a_verdict_and_moves_the_panel(service):
    args = {"qkey": "q189_W2025", "attribute": "TENURE", "group_a": "자가", "group_b": "월세 및 사글세", "adapter": "exp1"}
    client = FakeClient([{"tools": [("compare_groups", args)], "stop": "tool_use"}, {"text": ["네."]}])
    events = collect(client, service, [{"role": "user", "content": "자가랑 월세는 형편을 다르게 느껴?"}])
    assert [e for e, _ in events] == ["step", "panel", "step", "text", "done"]
    assert dict(events)["panel"]["state"] == {"qkey": "q189_W2025", "attribute": "TENURE", "adapter": "exp1"}
    result = result_json(client.calls[1])
    assert result == service.compare_groups(**args)
    assert isinstance(result["오차를_넘음"], bool) and result["판정"]
    # 지난 조사 값도 함께 준다 (없으면 대화 LLM이 '지난 조사 값을 못 찾았다'고 잘못 말한다)
    assert all(set(g["지난_조사_평균"]) == {"2023년", "2024년"} for g in result["집단"])


def test_compare_groups_rejects_a_group_of_another_attribute(service):
    args = {"qkey": "q189_W2025", "attribute": "TENURE", "group_a": "자가", "group_b": "여", "adapter": "exp1"}
    client = FakeClient([{"tools": [("compare_groups", args)], "stop": "tool_use"}, {"text": ["네."]}])
    events = collect(client, service, [{"role": "user", "content": "자가랑 여성 비교"}])
    assert "panel" not in [e for e, _ in events]
    assert tool_result(client.calls[1])["is_error"] is True


def test_explore_groups_ranks_all_33_groups(service):
    args = {"qkey": "q189_W2025", "adapter": "exp1", "option": ""}
    client = FakeClient([{"tools": [("explore_groups", args)], "stop": "tool_use"}, {"text": ["네."]}])
    events = collect(client, service, [{"role": "user", "content": "형편이 가장 좋다고 느끼는 사람들은?"}])
    result = result_json(client.calls[1])
    assert result["집단_수"] == sum(len(g) for g in service.store.groups.values())
    top, bottom = result["가장_높은_집단"], result["가장_낮은_집단"]
    diff = lambda r: float(r["같은_속성_평균과의_차이"].rstrip("점%p"))
    assert diff(top[0]) >= diff(top[-1]) >= diff(bottom[-1]) >= diff(bottom[0])
    assert diff(top[0]) > 0 > diff(bottom[0])
    assert top[0]["예측_평균"].count(".") == 1 and len(top[0]["예측_평균"].split(".")[1]) == 2   # 끝자리 0을 살린다
    assert result["가장_높은_집단_판정"]["집단"] == top[0]["집단"] and "예측 오차" in result["가장_높은_집단_판정"]["판정"]
    assert "_top_attribute" not in result
    assert dict(events)["panel"]["state"]["attribute"] == next(
        a for a, label in chat.config.ATTRIBUTE_LABELS.items() if label == top[0]["속성"])


def test_explore_groups_does_not_let_one_attribute_fill_the_ranking(service):
    """속성마다 예측 수준이 달라도, 같은 속성 안에서 벗어난 정도로 세우므로 모든 집단이 한 속성에서 나오지 않는다."""
    for qkey in ("q189_W2025", "q127_6_W2025"):
        result = service.explore_groups(qkey, "exp1")
        for side in ("가장_높은_집단", "가장_낮은_집단"):
            groups = result[side]
            assert not {"남", "여"} <= {g["집단"] for g in groups}    # 한 속성의 모든 집단이 한쪽 끝을 채우지 않는다


def test_explore_groups_needs_an_option_for_a_nominal_question(service):
    nominal = next(q for q in service.store.target_questions if q.scale_type == "명목형")
    client = FakeClient([{"tools": [("explore_groups", {"qkey": nominal.qkey, "adapter": "exp1", "option": ""})],
                          "stop": "tool_use"}, {"text": ["어느 보기로 볼까요?"]}])
    collect(client, service, [{"role": "user", "content": "..."}])
    assert tool_result(client.calls[1])["is_error"] is True
    result = service.explore_groups(nominal.qkey, "exp1", nominal.options[0])
    assert result["기준"] == f"예측_'{nominal.options[0]}'_비율_퍼센트"


import pytest


@pytest.mark.parametrize("raw", ["{\"qkey\": ", "}{ not json"])
def test_unreadable_tool_input_goes_back_as_an_error_and_the_loop_continues(service, raw):
    from langchain_core.messages import AIMessageChunk

    class Broken(FakeClient):
        async def _stream(self, messages, tools, kwargs):
            if self.calls:
                async for c in super()._stream(messages, tools, kwargs):
                    yield c
                return
            self.calls.append({"messages": []})
            yield AIMessageChunk(content=[{"type": "tool_use", "id": "tu_x", "name": "get_prediction", "input": {}, "index": 0}],
                                 tool_call_chunks=[{"name": "get_prediction", "args": raw, "id": "tu_x", "index": 0}])
            yield AIMessageChunk(content=[], response_metadata={"stop_reason": "tool_use"})

    client = Broken([{"text": ["다시 불러 보겠습니다."]}])
    events = collect(client, service, [{"role": "user", "content": "보여 줘"}])
    # 잘린 입력은 LangChain이 읽지 못한 호출로 두거나 빈 인자로 읽는다. 어느 쪽이든 오류로 돌아가고 대화는 이어진다
    assert [e for e, _ in events][-2:] == ["text", "done"] and "panel" not in [e for e, _ in events]
    assert tool_result(client.calls[1])["is_error"] is True


def test_explore_groups_can_rank_a_binary_question_by_its_second_option(service):
    binary = next(q for q in service.store.target_questions if q.scale_type == "이분형")
    second = service.explore_groups(binary.qkey, "exp1", binary.options[1])
    assert second["기준"] == f"예측_'{binary.options[1]}'_비율_퍼센트"
    assert service.explore_groups(binary.qkey, "exp1", "")["기준"] == f"예측_'{binary.options[0]}'_비율_퍼센트"


def test_chat_model_fails_fast_when_the_network_is_blocked():
    model = _real_model()
    timeout = model._async_client.timeout
    assert timeout.connect == 5.0 and timeout.read == 60.0 and model._async_client.max_retries == 1


def test_agent_step_names_sub_items_with_their_question(service):
    """'버스'처럼 여러 문항에 같은 항목이 있으므로 질문 줄기를 앞에 붙여 구별한다."""
    from suwon_chat.chat import _question_label
    infra, satisfaction = _question_label(service, "q51_1_W2025"), _question_label(service, "q52_1_W2025")
    assert infra != satisfaction and "버스" in infra and " — " in infra
    assert _question_label(service, "q189_W2025").startswith("한국사회의")
