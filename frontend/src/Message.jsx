import Markdown from "react-markdown";
import remarkMath from "remark-math";
import remarkGfm from "remark-gfm";
import rehypeKatex from "rehype-katex";

const TOOL_LABELS = {
  search_notes: "Searched the notes",
  calculate: "Calculated",
  solve_equation: "Solved an equation",
  check_answer: "Checked your answer",
  get_progress: "Looked at your progress",
};

const Rich = ({ children }) => (
  <Markdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]}>{children}</Markdown>
);

export default function Message({ role, text, steps = [], sources = [] }) {
  if (role === "user") return <div className="msg user">{text}</div>;
  return (
    <div className="msg tutor">
      <Rich>{text}</Rich>
      {sources.length > 0 && (
        <details>
          <summary>Sources ({sources.length})</summary>
          {sources.map((s) => (
            <div className="source" key={s.n}>
              <strong>[{s.n}] {s.source}</strong>
              <Rich>{s.text}</Rich>
            </div>
          ))}
        </details>
      )}
      {steps.length > 0 && (
        <details>
          <summary>How I worked this out ({steps.length} {steps.length === 1 ? "step" : "steps"})</summary>
          <ol className="steps">
            {steps.map((s, i) => (
              <li key={i}>
                {TOOL_LABELS[s.tool] ?? s.tool}
                <code>{Object.values(s.args).join(" | ")}</code>
                {s.tool !== "search_notes" && s.tool !== "get_progress" && <code>→ {JSON.stringify(s.result)}</code>}
              </li>
            ))}
          </ol>
        </details>
      )}
    </div>
  );
}
