import { useState } from "react";
import { Link, useLocation } from "react-router";
import { useAuth } from "../auth";
import { api } from "../client";
import Logo from "./Logo";

/** Shown on /learn when nobody is logged in. One click to start. */
export default function GuestStart() {
  const { setUser } = useAuth();
  const { state } = useLocation(); // carries a question picked on the front page
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function start() {
    setBusy(true);
    setError("");
    try {
      setUser(await api.guest());
    } catch (err) {
      setError((err as Error).message);
      setBusy(false);
    }
  }

  return (
    <div className="auth-page">
      <Logo />
      <main>
        <h1>Start learning</h1>
        <p>Guest chats stay for 24 hours. With an account, you keep them.</p>
        <div className="choices">
          <p className="form-error" role="alert">{error}</p>
          <button type="button" className="button" disabled={busy} onClick={start}>{busy ? "One moment…" : "Start as a guest"}</button>
          <Link to="/login" state={state} className="button outline">Log in</Link>
          <Link to="/signup" state={state} className="button outline">Create account</Link>
        </div>
        <p className="fine">
          Questions are answered by Google's Gemini, or Groq as a backup, and may be used to improve their products. Leave
          out names and other personal details. Kanakku is for adults aged 18 and over.
        </p>
      </main>
    </div>
  );
}
