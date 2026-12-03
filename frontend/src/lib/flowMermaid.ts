import type { AgentStep, FlowMessage } from "../types";

/**
 * 대화 LLM과 주고받은 LangChain 메시지(SystemMessage, HumanMessage, AIMessage, ToolMessage)를
 * Mermaid 순서도(sequenceDiagram)로 바꾼다.
 *
 * 서버가 보낸 메시지 흐름(flow)이 있으면 그것을 쓴다. 없으면(저장된 답변, 예전 대화) 작업 과정 기록으로
 * 같은 모양을 다시 만들고 `rebuilt`를 참으로 둔다.
 */
export function flowMermaid(
  flow: FlowMessage[] | undefined,
  steps: AgentStep[],
  question: string,
  answerChars: number,
): { code: string; rebuilt: boolean } {
  const rebuilt = !flow || flow.length === 0;
  const messages = rebuilt ? fromSteps(steps, question, answerChars) : flow;
  const byId = new Map(steps.map((s) => [s.id, s]));
  const seen = new Set<string>(); // 한 번 보인 문항은 다음 호출부터 생략한다 (집단 A·B처럼 바뀌는 입력이 보이게)
  const out = [
    "sequenceDiagram",
    "  autonumber",
    "  participant U as 사용자",
    "  participant L as 대화 LLM (Claude)",
    "  participant T as 도구",
  ];
  // 한 칸의 글은 줄을 직접 나눈다(<br/>). Mermaid가 알아서 꺾으면 줄이 들쭉날쭉해진다
  const lines = (...parts: (string | false | undefined)[]) =>
    parts.filter((p): p is string => !!p).map(esc).join("<br/>");
  for (const m of messages) {
    switch (m.type) {
      case "SystemMessage":
        out.push(`  Note over U,L: ${lines(`SystemMessage · 규칙과 도구 설명${m.chars ? ` ${m.chars.toLocaleString()}자` : ""}`)}`);
        break;
      case "history":
        out.push(`  Note over U,L: ${lines(`이전 대화 ${m.count}개 (글만)`)}`);
        break;
      case "HumanMessage":
        out.push(`  U->>L: ${lines("HumanMessage", `“${clip(m.text, 30)}”`, m.screen && "+ 지금 화면 상태")}`);
        break;
      case "AIMessage": {
        const head = `판단 ${m.turn} · AIMessage${m.thinking ? " · 생각 포함" : ""}`;
        if (m.tool_calls.length === 0) {
          out.push(`  Note over L: ${lines(head)}`);
          out.push(`  L->>U: ${lines("AIMessage · 최종 답변", `${m.chars.toLocaleString()}자`)}`);
          break;
        }
        out.push(`  Note over L: ${lines(head, m.text && `“${clip(m.text, 24)}”`)}`);
        for (const c of m.tool_calls) out.push(`  L->>T: ${lines(`tool_call · ${c.name}`, args(byId.get(c.id), c.args, seen))}`);
        break;
      }
      case "ToolMessage": {
        const step = byId.get(m.tool_call_id);
        const failed = m.status === "error";
        const head = `ToolMessage${failed ? " · 실패" : ""}${m.chars ? ` · ${m.chars.toLocaleString()}자` : ""}`;
        out.push(`  T-->>L: ${lines(head, ...result(step?.summary))}`);
        break;
      }
    }
  }
  return { code: out.join("\n") + "\n", rebuilt };
}

/** 작업 과정 기록만 있을 때: 같은 차례에 부른 도구를 한 AIMessage로 묶고, 끝에 최종 답변을 붙인다 */
function fromSteps(steps: AgentStep[], question: string, answerChars: number): FlowMessage[] {
  const out: FlowMessage[] = [{ type: "SystemMessage", chars: 0 }, { type: "HumanMessage", text: clip(question, 80), screen: false }];
  const turns = [...new Set(steps.map((s) => s.turn))];
  for (const turn of turns) {
    const group = steps.filter((s) => s.turn === turn);
    out.push({
      type: "AIMessage",
      turn,
      text: clip(group.find((s) => s.note)?.note ?? "", 80),
      chars: 0,
      thinking: false,
      tool_calls: group.map((s) => ({ id: s.id, name: s.tool, args: s.raw })),
      stop_reason: "tool_use",
    });
    for (const s of group)
      out.push({ type: "ToolMessage", tool_call_id: s.id, name: s.tool, status: s.state === "error" ? "error" : "success", chars: 0 });
  }
  out.push({
    type: "AIMessage",
    turn: (turns.at(-1) ?? 0) + 1,
    text: "",
    chars: answerChars,
    thinking: false,
    tool_calls: [],
    stop_reason: "end_turn",
  });
  return out;
}

/** 도구 입력: 작업 과정의 읽기 쉬운 입력에서 늘 같은 값(어댑터, 함께 볼 값)은 빼고 핵심만 짧게 */
const SKIP = new Set(["어댑터", "함께 볼 값", "보기 순서"]);
function args(step: AgentStep | undefined, raw: Record<string, unknown>, seen: Set<string>): string {
  const pairs: [string, string][] = step?.input.length
    ? step.input
    : Object.entries(raw).map(([k, v]) => [k, typeof v === "string" ? v : JSON.stringify(v)]);
  const shown = pairs.filter(([k, v]) => {
    if (SKIP.has(k)) return false;
    if (k !== "문항") return true;
    const fresh = !seen.has(v);
    seen.add(v);
    return fresh;
  });
  return clip(shown.map(([k, v]) => `${k}=${k === "문항" ? clip(v, 16) : v}`).join(", "), 36);
}

/** 도구 결과 요약을 두 줄로: 무엇을 했나 / 판정이나 함께 넘긴 근거 문서 */
function result(summary: string | undefined): string[] {
  if (!summary) return [];
  const [what, ...rest] = summary.split(" · ");
  const tail = rest.join(" · ");
  const verdict = tail.match(/→\s*([^·]+)$/)?.[1]?.trim();
  const docs = tail.match(/문서 (\d+)건/)?.[1];
  return [
    clip(what, 30),
    verdict ? `→ ${clip(verdict, 26)}` : docs ? `+ 근거 문서 검색(RAG) ${docs}건` : "",
  ].filter(Boolean);
}

function clip(text: string, n: number): string {
  const t = text.replace(/\s+/g, " ").trim();
  return t.length <= n ? t : `${t.slice(0, n)}…`;
}

/** Mermaid 글에서 뜻이 있는 글자(#, ;, <, >, 줄바꿈)를 엔티티로 바꾼다 */
function esc(text: string): string {
  return text
    .replace(/[\r\n]+/g, " ")
    .replace(/[#;<>"]/g, (c) => ({ "#": "#35;", ";": "#59;", "<": "#60;", ">": "#62;", '"': "#quot;" })[c] ?? c);
}
