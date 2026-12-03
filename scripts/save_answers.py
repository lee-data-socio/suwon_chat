"""추천 질문을 실제 대화 모델로 한 번씩 돌려 답변을 저장한다.

    python scripts/save_answers.py [시나리오 id …]     # id를 주면 그것만 새로 받는다

앱 서버가 돌고 API 키가 설정돼 있어야 한다. 주소는 SUWON_URL (기본 http://localhost:8000). 결과는 backend/suwon_chat/saved_answers.json에 쓴다.
서버에 접속 비밀번호가 있으면 환경 변수나 .env의 APP_PASSWORD를 쓴다.
에이전트 작업 과정(step 이벤트)도 함께 저장해, 저장된 답변을 내보낼 때 같은 과정을 보인다.
저장한 뒤에는 사람이 읽고 고친다. 대화 모델을 쓸 수 없을 때 이 글이 그대로 화면에 나간다.
"""
import base64
import datetime
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = os.environ.get("SUWON_URL", "http://localhost:8000").rstrip("/")
OUT = ROOT / "backend" / "suwon_chat" / "saved_answers.json"
SCENARIOS = json.loads((ROOT / "backend" / "suwon_chat" / "scenarios.json").read_text(encoding="utf-8"))


def _password() -> str:
    if os.environ.get("APP_PASSWORD"):
        return os.environ["APP_PASSWORD"]
    env = ROOT / ".env"
    for line in env.read_text(encoding="utf-8").splitlines() if env.exists() else []:
        if line.strip().startswith("APP_PASSWORD="):
            return line.split("=", 1)[1].strip().strip("\"'")
    return ""


def _request(url: str, body: bytes | None = None) -> urllib.request.Request:
    req = urllib.request.Request(url, body, {"content-type": "application/json"})
    if _password():
        req.add_header("Authorization", "Basic " + base64.b64encode(f"u:{_password()}".encode()).decode())
    return req


def ask(prompt: str) -> dict:
    body = json.dumps({"messages": [{"role": "user", "content": prompt}], "panel": None}).encode()
    req = _request(f"{BASE}/api/chat", body)
    text, event, steps, panels, new_questions, flow = "", None, [], [], [], []
    mark = 0          # 마지막으로 글 아닌 이벤트가 온 자리. 그 뒤 도구 직전에 쓴 글은 답변이 아니라 작업 과정의 말이다
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            line = raw.decode().rstrip("\n")
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                d = json.loads(line[6:])
                if event == "text":
                    text += d["delta"]
                    continue
                if event == "panel":
                    panel = {**d["state"], "compare": d["compare"]}
                    panels = [p for p in panels if {**p, "compare": None} != {**panel, "compare": None}] + [panel]
                elif event == "step":
                    if d["phase"] == "start":
                        note = text[mark:].strip()
                        text = text[:mark]
                        if note:
                            d = {**d, "note": note}
                        if d.get("tool") == "predict_new_question":
                            new_questions.append(d.get("raw") or {})
                    steps.append(d)
                elif event == "flow":
                    flow = d["messages"]
                elif event == "saved":
                    sys.exit("대화 모델 대신 저장된 답변이 돌아왔다. API 키와 연결을 확인한다.")
                elif event == "error":
                    sys.exit(f"대화 실패: {d}")
                mark = len(text)
    return {"text": text.strip(), "panels": panels, "new_questions": new_questions, "steps": steps, "flow": flow}


def main() -> None:
    only = set(sys.argv[1:])
    saved = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    status = json.load(urllib.request.urlopen(_request(f"{BASE}/api/chat/status")))
    for s in SCENARIOS:
        if only and s["id"] not in only:
            continue
        answer = ask(s["prompt"])
        want = s["panel"]
        if want and not any(all(p[k] == want[k] for k in ("qkey", "attribute", "adapter")) for p in answer["panels"]):
            print(f"  주의: {s['id']}의 답변이 띄운 장면에 추천 질문의 장면이 없다: {answer['panels']}")
            answer["panels"] = [dict(want)] + answer["panels"]
        saved[s["id"]] = {"prompt": s["prompt"], **answer, "model": status["model"],
                          "saved_at": datetime.date.today().isoformat(), "reviewed": False}
        # 하나 받을 때마다 쓴다. 중간에 실패해도 앞의 (요금을 낸) 답변은 남는다
        OUT.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{s['id']}: {len(answer['text'])}자, 도구 {sum(st['phase'] == 'start' for st in answer['steps'])}번")
    print("저장:", OUT)


if __name__ == "__main__":
    main()
