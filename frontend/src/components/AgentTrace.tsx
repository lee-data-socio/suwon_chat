import { useState } from "react";
import { Bot, Check, ChevronDown, CircleCheck, CircleX, FileText, LoaderCircle, MessageSquare, PencilLine, Workflow } from "lucide-react";
import type { Theme } from "../lib/color";
import { flowMermaid } from "../lib/flowMermaid";
import type { AgentStep, FlowMessage, NoDocuments } from "../types";
import { FlowModal } from "./FlowModal";

const seconds = (ms: number) => (ms < 1000 ? `${ms}ms` : `${(ms / 1000).toFixed(1)}초`);

/** 문서를 찾아봤지만 붙이지 않은 까닭. 가장 가까운 쪽도 기준 유사도에 못 미쳤다 */
const noDocuments = ({ best, min_score }: NoDocuments) =>
  best !== null && min_score !== null
    ? `관련 문서 없음 (가장 가까운 쪽 유사도 ${best.toFixed(2)} < 기준 ${min_score.toFixed(2)})`
    : "관련 문서 없음";

/**
 * 에이전트 작업 과정. 대화 LLM이 질문을 읽고 어떤 도구를 어떤 입력으로 불렀는지,
 * 도구가 무엇을 돌려주었는지를 차례대로 남긴다 (① 도구 호출 → ② 실행 → ③ 결과 반환 → 답변 작성).
 */
export function AgentTrace({
  steps,
  pending,
  elapsedMs,
  writing,
  failed,
  picked,
  flow,
  question,
  answerChars,
  theme,
}: {
  steps: AgentStep[];
  pending: boolean;
  elapsedMs?: number;
  /** 답변 글이 나오고 있다 */
  writing: boolean;
  /** 답변이 오류나 끊김으로 끝났다 */
  failed: boolean;
  /** 답변에 쓴 문항 (결과 카드와 다른 도구의 입력) */
  picked: Set<string>;
  /** 대화 LLM과 주고받은 LangChain 메시지 (없으면 작업 과정으로 다시 그린다) */
  flow?: FlowMessage[];
  question: string;
  answerChars: number;
  theme: Theme;
}) {
  const [showFlow, setShowFlow] = useState(false);
  const turns: AgentStep[][] = [];
  for (const s of steps) {
    const last = turns.at(-1);
    if (last && last[0].turn === s.turn) last.push(s);
    else turns.push([s]);
  }
  const thinking = pending && !writing && !steps.some((s) => s.state === "running");
  return (
    <details className="trace" open>
      <summary className="trace-head">
        <Bot size={15} aria-hidden />
        <strong>에이전트 작업 과정</strong>
        <span>
          도구 {steps.length}번 호출{!pending && elapsedMs ? ` · 전체 ${seconds(elapsedMs)}` : ""}
        </span>
        <ChevronDown size={14} className="trace-chevron" aria-hidden />
      </summary>
      <ol className="trace-turns">
        {turns.map((group) => (
          <li key={group[0].id} className="trace-turn">
            <div className="trace-turn-head">
              <span className="trace-badge">대화 LLM 판단 {group[0].turn}</span>
              <span>도구 {group.length}개를 고름</span>
            </div>
            {group.map((s) => s.note).filter(Boolean).map((note, i) => (
              <p key={i} className="trace-note">
                <MessageSquare size={12} aria-hidden /> {note}
              </p>
            ))}
            <ol className="trace-steps">
              {group.map((s) => (
                <Step key={s.id} s={s} picked={picked} />
              ))}
            </ol>
          </li>
        ))}
        {thinking && (
          <li className="trace-turn trace-now">
            <LoaderCircle size={13} className="spin" aria-hidden /> 대화 LLM이 결과를 읽고 다음 행동을 정하는 중
          </li>
        )}
        {(writing || !pending) && !failed && (
          <li className="trace-turn trace-final">
            <PencilLine size={13} aria-hidden /> 대화 LLM이 도구 결과를 읽고 답변 작성
          </li>
        )}
      </ol>
      {!pending && (
        <button className="trace-flow-btn" onClick={() => setShowFlow(true)}>
          <Workflow size={13} aria-hidden /> 메시지 흐름 보기 (Mermaid)
        </button>
      )}
      {showFlow && (
        <FlowModal {...flowMermaid(flow, steps, question, answerChars)} theme={theme} onClose={() => setShowFlow(false)} />
      )}
    </details>
  );
}

function Step({ s, picked }: { s: AgentStep; picked: Set<string> }) {
  const Icon = s.state === "running" ? LoaderCircle : s.state === "done" ? CircleCheck : CircleX;
  return (
    <li className={`trace-step is-${s.state}`}>
      <div className="trace-step-head">
        <Icon size={14} className={s.state === "running" ? "spin" : undefined} aria-hidden />
        <strong>{s.label}</strong>
        {s.tool && <code>{s.tool}</code>}
        {s.ms !== undefined && s.state !== "running" && <span className="trace-ms">{seconds(s.ms)}</span>}
      </div>
      {s.input.length > 0 && (
        <div className="trace-row">
          <span className="trace-key">입력</span>
          <span className="trace-args">
            {s.input.map(([k, v]) => (
              <span key={k} className="trace-arg">
                <em>{k}</em> {v}
              </span>
            ))}
          </span>
        </div>
      )}
      <div className="trace-row">
        <span className="trace-key">결과</span>
        <span className="trace-out">{s.state === "running" ? "실행 중…" : s.summary}</span>
      </div>
      {s.candidates && s.candidates.length > 0 && (
        <ol className="trace-cands">
          {s.candidates.map((c) => (
            <li key={c.qkey} className={picked.has(c.qkey) ? "is-picked" : undefined}>
              <span>{c.text}</span>
              {c.concept && <span className="trace-concept">{c.concept}</span>}
              {c.score !== undefined && <span className="trace-score">유사도 {c.score.toFixed(2)}</span>}
              {picked.has(c.qkey) && (
                <span className="trace-picked">
                  <Check size={11} aria-hidden /> 고른 문항
                </span>
              )}
            </li>
          ))}
        </ol>
      )}
      {s.documents && s.documents.length > 0 && (
        <div className="trace-docs">
          <span className="trace-docs-head">근거 문서 검색(RAG) · 임베딩 유사도가 가장 높은 쪽</span>
          <ol>
            {s.documents.map((d) => (
              <li key={`${d.title}:${d.page}`}>
                <FileText size={11} aria-hidden /> 「{d.title}」 {d.page}쪽
                <span className="trace-score">유사도 {d.score.toFixed(2)}</span>
              </li>
            ))}
          </ol>
        </div>
      )}
      {s.no_documents && (
        <div className="trace-docs">
          <span className="trace-docs-head">근거 문서 검색(RAG) · {noDocuments(s.no_documents)}</span>
        </div>
      )}
      {s.tool && (
        <details className="trace-raw">
          <summary>대화 LLM이 보낸 호출 그대로</summary>
          <pre>{JSON.stringify({ name: s.tool, args: s.raw }, null, 2)}</pre>
        </details>
      )}
    </li>
  );
}
