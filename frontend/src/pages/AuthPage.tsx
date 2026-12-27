import { type FormEvent, useState } from "react";
import { Link, Navigate, useLocation } from "react-router";
import { api } from "../client";
import { useAuth } from "../auth";
import Logo from "../components/Logo";

export default function AuthPage({ mode }: { mode: "login" | "signup" }) {
  const { user, setUser } = useAuth();
  const location = useLocation(); // carries a question picked on the front page
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const signup = mode === "signup";

  // Guests may stay here: signing up or logging in is how they keep their chats.
  if (user && !user.guest) return <Navigate to={location.state?.from ?? "/learn"} state={location.state} replace />;

  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    const email = String(form.get("email")).trim();
    const password = String(form.get("password"));
    setBusy(true);
    setError("");
    try {
      setUser(await (signup ? api.signup(email, password) : api.login(email, password)));
    } catch (err) {
      setError((err as Error).message);
      setBusy(false);
    }
  }

  return (
    <div className="auth-page">
      <Logo />
      <main>
        <h1>{signup ? "Create your account" : "Welcome back"}</h1>
        <p>
          {user?.guest ? "Your guest chats and progress will move to your account."
            : signup ? "It saves your chats and remembers what to practise." : "Log in to pick up where you left off."}
        </p>
        <form onSubmit={submit}>
          <label>Email<input name="email" type="email" autoComplete="email" required /></label>
          <label>
            Password
            <input name="password" type="password" required maxLength={128} minLength={signup ? 8 : undefined}
              autoComplete={signup ? "new-password" : "current-password"} aria-describedby={signup ? "password-help" : undefined} />
            {signup && <small id="password-help">At least 8 characters.</small>}
          </label>
          <p className="form-error" role="alert">{error}</p>
          <button className="button" disabled={busy}>{busy ? "One moment…" : signup ? "Create account" : "Log in"}</button>
        </form>
        {signup && <p className="fine">Questions are answered by Google's Gemini, or Groq as a backup, and may be used to improve their products. Leave out names and other personal details. Kanakku is for adults aged 18 and over.</p>}
        <p>
          {signup ? "Already have an account? " : "New here? "}
          <Link to={signup ? "/login" : "/signup"} state={location.state}>{signup ? "Log in" : "Create an account"}</Link>
        </p>
        {!user && <p><Link to="/learn" state={location.state}>Try it without an account</Link></p>}
      </main>
    </div>
  );
}
