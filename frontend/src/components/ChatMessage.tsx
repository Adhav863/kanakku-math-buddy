import { memo } from "react";
import Markdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import type { Message, Step } from "../types";

const TOOL_LABELS: Record<string, string> = {
  search_notes: "Searched the notes",
  calculate: "Calculated",
  solve_equation: "Solved an equation",
  differentiate: "Found a derivative",
  integrate: "Found an integral",
  limit: "Found a limit",
  matrix: "Worked with matrices",
  check_answer: "Checked your answer",
  get_progress: "Looked at your progress",
};

const Rich = ({ children }: { children: string }) => (
  <Markdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]}>{children}</Markdown>
);

function result(step: Step): string | null {
  if (step.tool === "search_notes" || step.tool === "get_progress") return null;
  return Object.entries(step.result).map(([key, value]) =>
    `${key.replaceAll("_", " ")}: ${typeof value === "string" ? value : JSON.stringify(value)}`).join(", ");
}

// memo: old messages don't redraw their maths each time you type.
export default memo(function ChatMessage({ role, text, steps, sources }: Message) {
  if (role === "user") return <div className="msg mine">{text}</div>;
  return (
    <div className="msg">
      <Rich>{text}</Rich>
      {sources.length > 0 && (
        <details>
          <summary>From the notes ({sources.length})</summary>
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
          <ol>
            {steps.map((s, i) => (
              <li key={i}>
                {TOOL_LABELS[s.tool] ?? s.tool}
                <code>{Object.values(s.args).join(" | ")}</code>
                {result(s) && <code>{result(s)}</code>}
              </li>
            ))}
          </ol>
        </details>
      )}
    </div>
  );
});
