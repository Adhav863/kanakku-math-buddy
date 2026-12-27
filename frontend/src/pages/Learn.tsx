import "katex/dist/katex.min.css";
import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useLocation, useNavigate, useParams } from "react-router";
import { api, ApiError } from "../client";
import { useAuth } from "../auth";
import ChatMessage from "../components/ChatMessage";
import GuestStart from "../components/GuestStart";
import Sidebar from "../components/Sidebar";
import { getOwnKey } from "../ownKey";
import type { Conversation, Message, TopicProgress, User } from "../types";

const STARTERS = [
  "Explain this topic from the start: ",
  "Give me a practice problem",
  "I got x = 4 for 3x + 5 = 20. Is that right?",
  "How do I teach fractions with things at home?",
];

function savedClass(): number | null {
  try {
    return Number(localStorage.getItem("class_level")) || null;
  } catch {
    return null; // storage can be blocked in private windows
  }
}

export default function Learn() {
  const { user } = useAuth();
  if (user === undefined) return <p className="loading">Opening your chats…</p>;
  // Leaving removes <Chat> and everything in it, so the next person on this
  // computer never sees the last person's messages.
  return user ? <Chat user={user} /> : <GuestStart />;
}

function Chat({ user }: { user: User }) {
  const { setUser } = useAuth();
  const { id: urlId = null } = useParams();
  const navigate = useNavigate();
  const location = useLocation();
  const picked = location.state as { ask?: string; level?: number } | null;

  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [progress, setProgress] = useState<TopicProgress[]>([]);
  const [chatId, setChatId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [level, setLevel] = useState<number | null>(picked?.level ?? savedClass());
  const [input, setInput] = useState(picked?.ask ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [ownKey, setOwnKeyState] = useState(getOwnKey);
  const [menuOpen, setMenuOpen] = useState(false);
  const end = useRef<HTMLDivElement>(null);
  const box = useRef<HTMLTextAreaElement>(null);
  const shown = useRef<string | null>(null); // the chat on screen, for the address-bar effect below
  const view = useRef(0); // goes up when you switch chats, so a late reply can't land in the wrong one

  const fail = useCallback((e: unknown) => {
    if (e instanceof ApiError && e.status === 401) setUser(null); // the session ended
    else setError((e as Error).message);
  }, [setUser]);

  const refresh = useCallback(() => {
    api.conversations().then(setConversations).catch(fail);
    api.progress().then(setProgress).catch(fail);
  }, [fail]);

  useEffect(refresh, [refresh]);

  const show = useCallback((id: string | null, next: Message[]) => {
    view.current++;
    shown.current = id;
    setChatId(id);
    setMessages(next);
    setBusy(false);
    setError("");
  }, []);

  // The address bar decides which chat is open. This runs only when the address changes.
  useEffect(() => {
    if (urlId === shown.current) return;
    show(urlId, []);
    if (!urlId) return;
    const mine = view.current;
    setBusy(true);
    api.conversation(urlId).then((c) => {
      if (view.current !== mine) return;
      setMessages(c.messages);
      setLevel(c.class_level);
    }).catch((e) => { if (view.current === mine) fail(e); })
      .finally(() => { if (view.current === mine) setBusy(false); });
  }, [urlId, show, fail]);

  useEffect(() => { end.current?.scrollIntoView({ block: "end" }); }, [messages, busy, error]);
  useEffect(() => { // the box grows with the text
    if (!box.current) return;
    box.current.style.height = "auto";
    box.current.style.height = `${box.current.scrollHeight + 2}px`;
  }, [input]);

  function chooseLevel(value: string) {
    const next = Number(value) || null;
    setLevel(next);
    try { localStorage.setItem("class_level", value); } catch { /* not remembered, still works */ }
  }

  async function send() {
    const text = input.trim();
    if (!text || busy) return;
    const mine = view.current;
    const before = messages;
    setInput("");
    setError("");
    setBusy(true);
    setMessages([...before, { role: "user", text, steps: [], sources: [] }]);
    try {
      const reply = await api.chat(text, chatId, level);
      setUser({ ...user, messages_left: reply.messages_left });
      refresh();
      if (view.current !== mine) return;
      setMessages((m) => [...m, { role: "model", text: reply.text, steps: reply.steps, sources: reply.sources }]);
      if (!chatId) {
        shown.current = reply.conversation.id;
        setChatId(reply.conversation.id);
        navigate(`/learn/${reply.conversation.id}`, { replace: true });
      }
    } catch (e) {
      if (view.current !== mine) return;
      // Put the message back in the box so nothing has to be retyped.
      setMessages(before);
      setInput(text);
      fail(e);
    } finally {
      if (view.current === mine) setBusy(false);
    }
  }

  function newChat() {
    setMenuOpen(false);
    setInput("");
    if (urlId) navigate("/learn");
    else show(null, []);
    box.current?.focus();
  }

  const title = conversations.find((c) => c.id === chatId)?.title;
  return (
    <div className="learn">
      <Sidebar conversations={conversations} progress={progress} activeId={chatId} open={menuOpen}
        ownKey={ownKey} onOwnKey={setOwnKeyState}
        onClose={() => setMenuOpen(false)} onNew={newChat}
        onRename={async (id, name) => { await api.rename(id, name); refresh(); }}
        onDelete={async (id) => { await api.remove(id); if (id === chatId) newChat(); refresh(); }} />

      <div className="chat">
        <header>
          <button type="button" className="menu" onClick={() => setMenuOpen(true)}>Chats</button>
          <h1>{title ?? "New chat"}</h1>
          <label>
            <span className="wide-only">Level</span>
            <select value={level ?? ""} onChange={(e) => chooseLevel(e.target.value)} aria-label="Class level">
              <option value="">Any class</option>
              {Array.from({ length: 12 }, (_, i) => <option key={i} value={i + 1}>Class {i + 1}</option>)}
            </select>
          </label>
        </header>

        <main>
          <div className="thread" aria-live="polite">
            {!chatId && messages.length === 0 && (
              <div className="welcome">
                <h2>What shall we work on?</h2>
                <p>Choose a class at the top, then ask a question or check an answer.</p>
                {STARTERS.map((s) => (
                  <button key={s} type="button" onClick={() => { setInput(s); box.current?.focus(); }}>{s.trim().replace(/:$/, "…")}</button>
                ))}
              </div>
            )}
            {messages.map((m, i) => <ChatMessage key={i} {...m} />)}
            {busy && <p className="thinking">{messages.at(-1)?.role === "user" ? "Working it out…" : "Opening the chat…"}</p>}
            {error && <p className="error" role="alert">{error}</p>}
            <div ref={end} />
          </div>
        </main>

        {user.guest && (
          <p className="guest-note">
            {ownKey ? "Using your own Gemini key." : `${user.messages_left} free ${user.messages_left === 1 ? "message" : "messages"} left today.`}{" "}
            <Link to="/signup" state={{ from: location.pathname }}>Create an account</Link> to keep your chats.
          </p>
        )}
        <form onSubmit={(e) => { e.preventDefault(); void send(); }}>
          <textarea ref={box} rows={1} value={input} maxLength={2000} placeholder="Ask a question or type your answer"
            aria-label="Message" onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); void send(); }
            }} />
          <button className="button" disabled={busy || !input.trim()}>Send</button>
        </form>
      </div>
    </div>
  );
}
