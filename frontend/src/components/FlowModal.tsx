import { useEffect, useRef, useState } from "react";
import { Check, Copy, X } from "lucide-react";
import type { Theme } from "../lib/color";

let renderCount = 0;

// 앱 본문과 같은 글꼴 (styles.css의 body). 이름이 다르면 그림 안 글자만 다른 글꼴로 나온다
const FONT_NAME = '"Pretendard Variable"';
const FONT = `${FONT_NAME}, Pretendard, system-ui, -apple-system, "Segoe UI", "Malgun Gothic", sans-serif`;

/** 앱의 색(styles.css의 :root 값)에 맞춘 Mermaid 색. Mermaid는 색을 계산하므로 반투명 대신 불투명 값을 쓴다 */
function themeVars(theme: Theme) {
  const dark = theme === "dark";
  const c = dark
    ? { surface: "#1a1a19", box: "#222220", line: "#3a3a37", ink: "#f0efec", ink2: "#c3c2b7", accent: "#3987e5", note: "#1c2a3b", noteLine: "#2f5a8c" }
    : { surface: "#fcfcfb", box: "#f5f5f2", line: "#d6d5cd", ink: "#0b0b0b", ink2: "#52514e", accent: "#2a78d6", note: "#eef4fc", noteLine: "#b9d3f2" };
  return {
    darkMode: dark,
    background: c.surface,
    fontFamily: FONT,
    fontSize: "13px",
    primaryColor: c.box,
    primaryTextColor: c.ink,
    primaryBorderColor: c.line,
    lineColor: c.ink2,
    actorBkg: c.box,
    actorBorder: c.line,
    actorTextColor: c.ink,
    actorLineColor: c.line,
    signalColor: c.ink2,
    signalTextColor: c.ink,
    noteBkgColor: c.note,
    noteBorderColor: c.noteLine,
    noteTextColor: c.ink,
    sequenceNumberColor: dark ? c.surface : "#ffffff",
  };
}

/**
 * 메시지 흐름 그림. 대화 LLM과 주고받은 LangChain 메시지를 Mermaid 순서도로 그린다.
 * Mermaid는 크기가 커서 이 창을 처음 열 때만 불러온다.
 */
export function FlowModal({
  code,
  rebuilt,
  theme,
  onClose,
}: {
  code: string;
  rebuilt: boolean;
  theme: Theme;
  onClose: () => void;
}) {
  const [tab, setTab] = useState<"diagram" | "code">("diagram");
  const [svg, setSvg] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);
  const [copied, setCopied] = useState(false);
  const box = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let alive = true;
    setSvg(null);
    setFailed(false);
    import("mermaid")
      .then(async ({ default: mermaid }) => {
        // Mermaid는 그릴 때 글자 폭을 재서 상자 크기를 정한다. 앱 글꼴이 다 온 뒤에 그려야 글자가 상자에 맞는다
        await document.fonts?.load(`13px ${FONT_NAME}`).catch(() => undefined);
        mermaid.initialize({
          startOnLoad: false,
          securityLevel: "strict",
          theme: "base",
          fontFamily: FONT,
          themeVariables: themeVars(theme),
          sequence: {
            mirrorActors: false,
            wrap: false,
            actorMargin: 70,
            width: 160,
            height: 44,
            boxMargin: 8,
            noteMargin: 8,
            messageMargin: 34,
            actorFontFamily: FONT,
            noteFontFamily: FONT,
            messageFontFamily: FONT,
            actorFontSize: 13.5,
            noteFontSize: 12.5,
            messageFontSize: 12.5,
          },
        });
        const { svg } = await mermaid.render(`flow-${++renderCount}`, code);
        if (alive) setSvg(svg);
      })
      .catch(() => alive && setFailed(true));
    return () => {
      alive = false;
    };
  }, [code, theme]);

  useEffect(() => {
    if (box.current && svg) box.current.innerHTML = svg; // securityLevel strict: Mermaid가 걸러 낸 SVG다
  }, [svg, tab]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const copy = () => {
    void navigator.clipboard?.writeText(code).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    });
  };

  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="report flow" role="dialog" aria-modal="true" aria-label="메시지 흐름">
        <header className="report-head">
          <div>
            <div className="report-kind">
              메시지 흐름 · LangChain 메시지
              {rebuilt && <span className="flow-rebuilt">작업 과정 기록으로 다시 그린 그림</span>}
            </div>
            <h2>대화 LLM이 질문을 받고 도구를 불러 답하기까지</h2>
            <p className="flow-legend">
              <code>HumanMessage</code> 질문 → <code>AIMessage</code> 대화 LLM의 판단(도구 호출) →{" "}
              <code>ToolMessage</code> 도구 결과 → … → <code>AIMessage</code> 최종 답변
            </p>
          </div>
          <button className="icon-btn" onClick={onClose} aria-label="닫기">
            <X size={18} />
          </button>
        </header>
        <div className="flow-tabs" role="tablist">
          <button role="tab" aria-selected={tab === "diagram"} className={tab === "diagram" ? "is-on" : undefined} onClick={() => setTab("diagram")}>
            그림
          </button>
          <button role="tab" aria-selected={tab === "code"} className={tab === "code" ? "is-on" : undefined} onClick={() => setTab("code")}>
            Mermaid 코드
          </button>
          <button className="flow-copy" onClick={copy}>
            {copied ? <Check size={13} aria-hidden /> : <Copy size={13} aria-hidden />} {copied ? "복사함" : "코드 복사"}
          </button>
        </div>
        <div className="report-body flow-body">
          {tab === "code" ? (
            <pre className="flow-code">{code}</pre>
          ) : failed ? (
            <p className="flow-msg">그림을 그리지 못했습니다. 'Mermaid 코드' 탭의 글을 mermaid.live에 붙여 넣어 볼 수 있습니다.</p>
          ) : svg ? (
            <div className="flow-svg" ref={box} />
          ) : (
            <p className="flow-msg">그리는 중…</p>
          )}
        </div>
      </div>
    </div>
  );
}
