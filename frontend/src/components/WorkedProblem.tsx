import { useState } from "react";

const STEPS = [
  { title: "x² − 5x + 6 = 0", hint: "Where does this curve touch the line? Try it before you ask for a hint." },
  { title: "? × ? = 6 and ? + ? = −5", hint: "Look for two numbers that multiply to 6 and add to −5." },
  { title: "(x − 2)(x − 3) = 0", hint: "They are −2 and −3. If two things multiply to zero, one of them must be zero." },
  { title: "x = 2 or x = 3", hint: "Those are the two places where the curve crosses." },
] as const;

// The picture is 7 by 7.5 squares of 60 units. sx and sy turn maths coordinates into picture coordinates.
const sx = (x: number) => (x + 1) * 60;
const sy = (y: number) => (6.5 - y) * 60;
const curve = Array.from({ length: 111 }, (_, i) => i * 0.05 - 0.25)
  .map((x) => `${sx(x).toFixed(1)},${sy(x * x - 5 * x + 6).toFixed(1)}`)
  .join(" ");

/** The front-page demo: the same one-hint-at-a-time idea that the tutor uses. */
export default function WorkedProblem() {
  const [step, setStep] = useState(0);
  const last = step === STEPS.length - 1;
  const current = STEPS[step]!;
  return (
    <figure className="worked" id="try">
      <svg viewBox="0 0 420 450" role="img" aria-label="Graph of y = x² − 5x + 6, a U-shaped curve that crosses the x-axis at 2 and 3">
        <path className="axis" d={`M-500 ${sy(0)}H920M${sx(0)} 0V450`} />bv
        {[1, 2, 3, 4, 5].map((n) => (
          <text key={n} x={sx(n)} y={sy(0) + 40} textAnchor="middle" className={last && (n === 2 || n === 3) ? "found" : ""}>{n}</text>
        ))}
        <polyline className="curve" points={curve} />
        {last && [2, 3].map((x) => <circle key={x} className="mark" cx={sx(x)} cy={sy(0)} r="13" />)}
      </svg>
      <figcaption>
        <div aria-live="polite">
          <strong>{current.title}</strong>
          <p>{current.hint}</p>
        </div>
        <button type="button" className="button" onClick={() => setStep(last ? 0 : step + 1)}>
          {last ? "Start again" : "Give me a hint"}
        </button>
      </figcaption>
    </figure>
  );
}
