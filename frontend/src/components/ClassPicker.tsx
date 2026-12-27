import { useEffect, useState } from "react";
import { api } from "../client";

const CLASSES = Array.from({ length: 12 }, (_, i) => i + 1);

/** The topics come from the notes themselves, so this list can't go out of date. */
export default function ClassPicker() {
  const [topics, setTopics] = useState<Record<string, string[]>>();
  const [failed, setFailed] = useState(false);
  const [selected, setSelected] = useState(8);
  useEffect(() => {
    api.topics().then(setTopics, () => setFailed(true));
  }, []);
  return (
    <div className="classes">
      <div className="class-numbers" role="group" aria-label="Choose a class">
        {CLASSES.map((c) => (
          <button key={c} type="button" aria-pressed={c === selected} aria-label={`Class ${c}`} onClick={() => setSelected(c)}>{c}</button>
        ))}
      </div>
      <div className="class-topics" aria-live="polite">
        {failed ? <p>The topic list couldn't load. Refresh the page to try again.</p> : (
          <ul aria-label={`Class ${selected} topics`}>{topics?.[selected]?.map((t) => <li key={t}>{t}</li>)}</ul>
        )}
      </div>
    </div>
  );
}
