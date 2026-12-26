import { useEffect, useRef, useState } from "react";
import { getProgress, newId, sendMessage } from "./api.js";
import Message from "./Message.jsx";

const STARTERS = [
  "Why does the quadratic formula work?",
  "Give me a practice problem",
  "I got x = 4 for 3x + 5 = 20. Is that right?",
  "A ₹800 shirt has 15% off. What do I pay?",
];

export default function App() {
  const [messages, setMessages] = useState([]);
  const [sessionId, setSessionId] = useState(newId);
  const [progress, setProgress] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const end = useRef(null);

  const refreshProgress = () => getProgress().then(setProgress).catch(() => {});
  useEffect(() => { refreshProgress(); }, []);
  useEffect(() => { end.current?.scrollIntoView({ block: "end" }); }, [messages, busy, error]);

  async function send(text) {
    const message = text.trim();
    if (!message || busy) return;
    setInput("");
    setError("");
    setBusy(true);
    setMessages((m) => [...m, { role: "user", text: message }]);
    try {
      const reply = await sendMessage(sessionId, message);
      setMessages((m) => [...m, { role: "tutor", ...reply }]);
      refreshProgress();
    } catch (e) {
      // Put the message back in the box so nothing has to be retyped.
      setMessages((m) => m.slice(0, -1));
      setInput(message);
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  function newChat() {
    setMessages([]);
    setError("");
    setSessionId(newId());
  }

  return (
    <div className="app">
      <header>
        <h1>Kanakku</h1>
        <button className="quiet" onClick={newChat} disabled={busy || !messages.length}>New chat</button>
      </header>

      {progress.length > 0 && (
        <section className="progress" aria-label="Your progress">
          {progress.map((p) => (
            <div key={p.topic}>
              <span>{p.topic}</span>
              <progress max="100" value={p.mastery} aria-label={`${p.topic} mastery`} />
              <span className="score">{p.mastery}%</span>
            </div>
          ))}
        </section>
      )}

      <main aria-live="polite">
        {messages.length === 0 && (
          <div className="welcome">
            <h2>What are you stuck on?</h2>
            <p>Ask about a topic, check an answer, or practise. Classes 8 to 10.</p>
            {STARTERS.map((s) => <button key={s} onClick={() => send(s)}>{s}</button>)}
          </div>
        )}
        {messages.map((m, i) => <Message key={i} {...m} />)}
        {busy && <div className="msg tutor thinking">Working it out…</div>}
        {error && <div className="error" role="alert">{error}</div>}
        <div ref={end} />
      </main>

      <form onSubmit={(e) => { e.preventDefault(); send(input); }}>
        <input value={input} onChange={(e) => setInput(e.target.value)} maxLength={2000}
          placeholder="Type a question or your answer" aria-label="Message" />
        <button disabled={busy || !input.trim()}>Send</button>
      </form>
    </div>
  );
}
