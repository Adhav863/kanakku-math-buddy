import { type FormEvent, useRef, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router";
import { api } from "../client";
import { useAuth } from "../auth";
import { setOwnKey } from "../ownKey";
import type { Conversation, TopicProgress } from "../types";
import Logo from "./Logo";

interface Props {
  conversations: Conversation[];
  progress: TopicProgress[];
  activeId: string | null;
  open: boolean;
  ownKey: string;
  onOwnKey: (key: string) => void;
  onClose: () => void;
  onNew: () => void;
  onRename: (id: string, title: string) => Promise<void>;
  onDelete: (id: string) => Promise<void>;
}

export default function Sidebar({ conversations, progress, activeId, open, ownKey, onOwnKey, onClose, onNew, onRename, onDelete }: Props) {
  const { user, setUser } = useAuth();
  const navigate = useNavigate();
  const from = { from: useLocation().pathname }; // come back to this chat after signing up
  const [renaming, setRenaming] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<Conversation | null>(null);
  const [error, setError] = useState("");
  const deleteChat = useRef<HTMLDialogElement>(null);
  const deleteGuest = useRef<HTMLDialogElement>(null);
  const keyDialog = useRef<HTMLDialogElement>(null);
  const deleteAccount = useRef<HTMLDialogElement>(null);

  async function attempt(action: () => Promise<void>) {
    setError("");
    try {
      await action();
    } catch (e) {
      setError((e as Error).message);
    }
  }

  function saveKey(key: string) {
    setOwnKey(key);
    onOwnKey(key);
    keyDialog.current?.close();
  }

  async function leave(end: () => Promise<void>) {
    await end();
    setOwnKey(""); // the next person on this computer shouldn't use it
    setUser(null);
    navigate("/learn", { replace: true });
  }

  function rename(e: FormEvent<HTMLFormElement>, id: string) {
    e.preventDefault();
    const title = String(new FormData(e.currentTarget).get("title")).trim();
    setRenaming(null);
    if (title) void attempt(() => onRename(id, title));
  }

  return (
    <>
      {open && <div className="backdrop" onClick={onClose} />}
      <aside className={open ? "sidebar open" : "sidebar"} aria-label="Chats" onKeyDown={(e) => e.key === "Escape" && onClose()}>
        <Logo />
        <button type="button" className="button" onClick={onNew}>New chat</button>

        <nav aria-label="Saved chats">
          {conversations.length === 0 && <p className="empty">{user?.guest ? "Your chats will be here for 24 hours." : "Your chats will be saved here."}</p>}
          <ul>
            {conversations.map((c) => (
              <li key={c.id} className={c.id === activeId ? "active" : ""}>
                {renaming === c.id ? (
                  <form onSubmit={(e) => rename(e, c.id)}>
                    <input name="title" defaultValue={c.title} maxLength={80} aria-label="Chat name" autoFocus
                      onKeyDown={(e) => { if (e.key === "Escape") { e.stopPropagation(); setRenaming(null); } }} />
                    <button>Save</button>
                  </form>
                ) : (
                  <>
                    <Link to={`/learn/${c.id}`} onClick={onClose} aria-current={c.id === activeId ? "page" : undefined}>{c.title}</Link>
                    {c.id === activeId && (
                      <div className="chat-actions">
                        <button type="button" onClick={() => setRenaming(c.id)}>Rename</button>
                        <button type="button" onClick={() => { setDeleting(c); deleteChat.current?.showModal(); }}>Delete</button>
                      </div>
                    )}
                  </>
                )}
              </li>
            ))}
          </ul>
        </nav>

        {progress.length > 0 && (
          <section className="progress" aria-label="Your progress">
            <h2>Your progress</h2>
            {progress.map((p) => (
              <div key={p.topic} title={`Last ${p.attempts} ${p.attempts === 1 ? "answer" : "answers"}`}>
                <span>{p.topic}</span><span>{p.mastery}%</span>
                <progress max={100} value={p.mastery} aria-label={p.topic} />
              </div>
            ))}
          </section>
        )}

        <p className="form-error" role="alert">{error}</p>
        <div className="account">
          {user?.guest ? (
            <>
              <span>These chats are temporary. Create an account to keep them.</span>
              <Link to="/signup" state={from}>Create account</Link>
              <Link to="/login" state={from}>Log in</Link>
              <button type="button" onClick={() => deleteGuest.current?.showModal()}>End and delete</button>
            </>
          ) : (
            <>
              <span>{user?.email}</span>
              <button type="button" onClick={() => attempt(() => leave(api.logout))}>Log out</button>
              <button type="button" onClick={() => deleteAccount.current?.showModal()}>Delete account</button>
            </>
          )}
          <button type="button" onClick={() => keyDialog.current?.showModal()}>{ownKey ? "Your Gemini key is on" : "Use my own Gemini key"}</button>
        </div>
      </aside>

      <dialog ref={deleteChat} aria-labelledby="delete-chat">
        <h2 id="delete-chat">Delete this chat?</h2>
        <p>“{deleting?.title}” will be gone for good. Your progress stays.</p>
        <div className="dialog-actions">
          <button type="button" onClick={() => deleteChat.current?.close()}>Keep it</button>
          <button type="button" className="danger" onClick={() => {
            deleteChat.current?.close();
            if (deleting) void attempt(() => onDelete(deleting.id));
          }}>Delete chat</button>
        </div>
      </dialog>

      <dialog ref={deleteGuest} aria-labelledby="delete-guest">
        <h2 id="delete-guest">End this guest session?</h2>
        <p>Your chats and progress will be deleted now. To keep them, create an account instead.</p>
        <div className="dialog-actions">
          <button type="button" onClick={() => deleteGuest.current?.close()}>Keep going</button>
          <button type="button" className="danger" onClick={() => { deleteGuest.current?.close(); void attempt(() => leave(api.logout)); }}>End and delete</button>
        </div>
      </dialog>

      <dialog ref={keyDialog} aria-labelledby="own-key">
        <h2 id="own-key">Use your own Gemini key</h2>
        <p>
          Your questions then use your quota, with no daily guest limit. Get a key
          from <a href="https://aistudio.google.com/apikey" target="_blank" rel="noreferrer">Google AI Studio</a>.
        </p>
        <p>The key stays in this browser tab until you close it. It is sent to our server with each question, and never saved there.</p>
        <form onSubmit={(e) => {
          e.preventDefault();
          const form = e.currentTarget;
          const key = String(new FormData(form).get("key")).trim();
          form.reset();
          saveKey(key);
        }}>
          <label>Gemini API key<input name="key" type="password" autoComplete="off" spellCheck={false} required minLength={20} maxLength={200} /></label>
          <div className="dialog-actions">
            {ownKey ? <button type="button" onClick={() => saveKey("")}>Remove key</button>
              : <button type="button" onClick={() => keyDialog.current?.close()}>Cancel</button>}
            <button className="primary">Use this key</button>
          </div>
        </form>
      </dialog>

      <dialog ref={deleteAccount} aria-labelledby="delete-account">
        <h2 id="delete-account">Delete your account?</h2>
        <p>This removes your email, chats and progress. It can't be undone.</p>
        <form onSubmit={(e) => {
          e.preventDefault();
          const form = e.currentTarget;
          const password = String(new FormData(form).get("password"));
          form.reset();
          deleteAccount.current?.close();
          void attempt(() => leave(() => api.deleteAccount(password)));
        }}>
          <label>Your password<input name="password" type="password" autoComplete="current-password" required /></label>
          <div className="dialog-actions">
            <button type="button" onClick={() => deleteAccount.current?.close()}>Keep my account</button>
            <button className="danger">Delete account</button>
          </div>
        </form>
      </dialog>
    </>
  );
}
