"""저장된 답변. 추천 질문의 답변을 미리 받아 검수해 두고, 대화 모델을 쓸 수 없을 때 대신 내보낸다.

글, 에이전트 작업 과정(step), 띄운 장면(panels), 새 문항 입력(new_questions)을 저장한다. 차트 자료와 참고 문서는
내보낼 때 다시 계산한다. 글과 작업 과정 속 숫자는 저장할 때의 값이므로, 예측 방식(실시간·사전 계산)이 바뀌면 차트와 조금 다를 수 있다.
저장된 답변은 화면에 "저장된 답변"이라고 표시된다.

    python scripts/save_answers.py      # 추천 질문을 실제로 돌려 saved_answers.json을 새로 만든다 (그 뒤 사람이 읽고 고친다)
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import AsyncIterator

from .service import Invalid, NotFound, Service, Unsupported

PATH = Path(__file__).with_name("saved_answers.json")
CHUNK = 12            # 한 번에 내보내는 글자 수 (받아 적는 것처럼 보이게)
DELAY = 0.02          # 조각 사이 간격(초)
# 이 오류로 대화가 시작도 못 했을 때 저장된 답변으로 넘어간다
FALLBACK_CODES = {"no_api_key", "auth", "connection", "api_error", "server_error", "rate_limited"}


def load(path: Path = PATH) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


async def replay(saved: dict, service: Service, reports, delay: float = DELAY) -> AsyncIterator[tuple[str, dict]]:
    """저장된 답변을 대화와 같은 이벤트로 내보낸다."""
    yield "saved", {"saved_at": saved.get("saved_at"), "model": saved.get("model")}
    # 저장할 때의 에이전트 작업 과정을 그대로 다시 보인다 (도구를 다시 돌리지는 않는다)
    for step in saved.get("steps") or []:
        yield "step", step
        if delay:
            await asyncio.sleep(delay * 5)
    panels = saved.get("panels") or ([saved["panel"]] if saved.get("panel") else [])
    shown_context = set()
    for panel in panels:
        try:
            prediction = service.prediction(panel["qkey"], panel["attribute"], panel["adapter"])
        except NotFound:
            continue                # 저장한 뒤 문항 목록이 바뀌었다. 그 장면은 건너뛴다
        state = {k: panel[k] for k in ("qkey", "attribute", "adapter")}
        yield "panel", {"state": state, "compare": panel.get("compare", "actual"), "prediction": prediction}
        if reports and reports.available and panel["qkey"] not in shown_context:
            shown_context.add(panel["qkey"])
            yield "context", {"qkey": panel["qkey"], "query": prediction["question"]["text"],
                              "items": reports.for_question(panel["qkey"])}
    for args in saved.get("new_questions") or []:
        try:
            prediction = service.new_prediction(str(args.get("question", "")), list(args.get("options") or []),
                                                bool(args.get("ordered")), args.get("attribute"), args.get("adapter"),
                                                list(args.get("off_scale_options") or []))
        except (NotFound, Unsupported, Invalid):
            continue                # 사전 계산 방식에서는 새 문항을 예측하지 못한다. 글만 내보낸다
        yield "new_prediction", {"prediction": prediction}
    text = saved["text"]
    for i in range(0, len(text), CHUNK):
        yield "text", {"delta": text[i:i + CHUNK]}
        if delay:
            await asyncio.sleep(delay)
    if saved.get("flow"):
        yield "flow", {"messages": saved["flow"]}       # 저장할 때 대화 LLM과 주고받은 메시지의 흐름
    yield "done", {"stop_reason": "saved"}
