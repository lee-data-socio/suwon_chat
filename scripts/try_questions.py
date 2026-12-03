"""질문 묶음을 실제 서버에 보내 에이전트 작업 과정과 답변을 마크다운으로 모은다. 시연 질문을 고를 때 쓴다.

    python scripts/try_questions.py 질문.json [결과.md] [--url http://127.0.0.1:8000]

질문.json: [{"id": "A1", "why": "보여 줄 것", "turns": ["첫 질문", "이어서 묻는 말", ...]}, ...]
- turns는 한 대화로 이어 보낸다. 이전 답변 글과 마지막 결과 카드(패널)를 화면처럼 함께 넘긴다.
- 비밀번호는 환경 변수나 .env의 APP_PASSWORD를 쓴다(출력하지 않는다). 대화 모델 요금이 든다.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def password() -> str:
    if os.environ.get("APP_PASSWORD"):
        return os.environ["APP_PASSWORD"]
    env = ROOT / ".env"
    for line in env.read_text(encoding="utf-8").splitlines() if env.exists() else []:
        if line.strip().startswith("APP_PASSWORD="):
            return line.split("=", 1)[1].strip().strip("\"'")
    return ""


def ask(url: str, messages: list[dict], panel: dict | None) -> list[tuple[str, dict]]:
    body = json.dumps({"messages": messages, "panel": panel}).encode()
    req = urllib.request.Request(f"{url}/api/chat", data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    pw = password()
    if pw:
        req.add_header("Authorization", "Basic " + base64.b64encode(f"u:{pw}".encode()).decode())
    events, name = [], None
    with urllib.request.urlopen(req, timeout=300) as res:
        for raw in res:
            line = raw.decode("utf-8").rstrip("\n")
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                events.append((name, json.loads(line[5:])))
    return events


def report(case: dict, url: str) -> str:
    out = [f"## {case['id']} · {case.get('why', '')}", ""]
    messages, panel = [], None
    for turn in case["turns"]:
        messages.append({"role": "user", "content": turn})
        started = time.perf_counter()
        events = ask(url, messages, panel)
        took = time.perf_counter() - started
        out += [f"**Q. {turn}**  ({took:.1f}초)", ""]
        text, mark = "", 0
        for name, d in events:
            if name == "step" and d["phase"] == "start":
                note, text = text[mark:].strip(), text[:mark]     # 화면처럼 도구 직전의 말은 작업 과정으로 옮긴다
                if note:
                    out.append(f"- 💬 _{note}_")
                args = ", ".join(f"{k}={v}" for k, v in d["input"])
                out.append(f"- [판단 {d['turn']}] **{d['label']}** `{d['tool']}` — {args}")
            elif name == "step":
                out.append(f"  - → {'' if d['ok'] else '**실패** '}{d['summary']} ({d['ms']}ms)")
                for c in d.get("candidates") or []:
                    out.append(f"    - 후보: {c['text']} ({c.get('concept') or '-'})")
                for doc in d.get("documents") or []:
                    out.append(f"    - 문서: 「{doc['title']}」 {doc['page']}쪽 ({doc['score']:.2f})")
            elif name == "panel":
                panel = d["state"]
            elif name == "text":
                text += d["delta"]
                continue
            elif name == "error":
                out.append(f"- **오류** {d['code']}: {d['message']}")
            elif name == "saved":
                out.append("- (저장된 답변)")
            mark = len(text)
        out += ["", "> " + text.strip().replace("\n", "\n> "), ""]
        messages.append({"role": "assistant", "content": text})
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cases")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    a = ap.parse_args()
    cases = json.loads(Path(a.cases).read_text(encoding="utf-8"))
    parts = []
    for case in cases:
        print(f"{case['id']} …", flush=True)
        try:
            parts.append(report(case, a.url))
        except Exception as e:          # 한 질문이 실패해도 나머지는 돌린다
            parts.append(f"## {case['id']}\n\n**실행 실패**: {e!r}\n")
    doc = "\n\n".join(parts) + "\n"
    if a.out:
        Path(a.out).write_text(doc, encoding="utf-8")
        print(f"→ {a.out}")
    else:
        print(doc)


if __name__ == "__main__":
    main()
