import { Link } from "react-router";
import { useAuth } from "../auth";
import ClassPicker from "../components/ClassPicker";
import Logo from "../components/Logo";
import WorkedProblem from "../components/WorkedProblem";

const QUESTIONS = [
  ["Parents", "My daughter writes 52 − 27 = 35. How do I explain borrowing?", 2],
  ["Teachers", "Give me an activity that shows why minus times minus is plus.", 7],
  ["Learning again", "I forgot calculus. What does a derivative actually tell me?", 11],
] as const;

export default function Home() {
  const { user } = useAuth();
  return (
    <div className="home">
      <header className="site-header">
        <Logo />
        <nav aria-label="Main">
          <a href="#how" className="wide-only">How it teaches</a>
          <a href="#classes" className="wide-only">Classes</a>
          {user && !user.guest ? null : <Link to="/login">Log in</Link>}
          <Link to="/learn" className="button small">{user ? "Open my chats" : "Start learning"}</Link>
        </nav>
      </header>

      <main>
        <section className="hero">
          <div className="hero-text">
            <h1>Maths, one step at a time.</h1>
            <p>Kanakku is your math buddy for Class 1 to 12. Ask a question, get a hint, and work it out yourself.</p>
            <p className="audience">For parents, teachers and adults learning again.</p>
            <Link to="/learn" className="button">Start learning</Link>
            <p className="no-account">No account needed.</p>
          </div>
          <WorkedProblem />
        </section>

        <section className="how" id="how">
          <h2>A good tutor doesn't just give you the answer.</h2>
          <div className="features">
            <article>
              <p><strong>Hints first.</strong> You get the next step, not the whole solution. Ask for the full working whenever you want it.</p>
              <div className="sample chat-sample">
                <span className="said">I got x = 4 for 3x + 5 = 20</span>
                <span>Close. What do you get when you take 5 from 20?</span>
              </div>
            </article>
            <article>
              <p><strong>Answers that are checked.</strong> A maths engine does every calculation, because AI on its own makes mistakes.</p>
              <div className="sample sums-sample">
                <span>3478 × 926</span>
                <span>= 3,220,628</span>
                <svg viewBox="0 0 60 44" aria-hidden="true"><path d="M5 24 21 39 55 5" /></svg>
              </div>
            </article>
            <article>
              <p><strong>Notes you can open.</strong> Explanations point to the note they came from, so you can read it yourself.</p>
              <div className="sample note-sample">
                <span>D &lt; 0 means no real roots <b>[1]</b></span>
                <span className="note"><b>[1]</b> Quadratic Equations: The discriminant and nature of roots</span>
              </div>
            </article>
            <article>
              <p><strong>Practice where you need it.</strong> Kanakku remembers which topics went wrong and brings them back.</p>
              <div className="sample bars-sample">
                {([["Fractions", 40], ["Decimals", 70], ["Percentages", 90]] as const).map(([topic, score]) => (
                  <span key={topic}>{topic}<i style={{ width: `${score}%` }} /></span>
                ))}
              </div>
            </article>
          </div>
        </section>

        <section className="board" id="classes">
          <h2>Pick a class. See what's inside.</h2>
          <ClassPicker />
        </section>

        <section className="ask">
          <h2>Ask it the way you'd ask a friend.</h2>
          <ul>
            {QUESTIONS.map(([who, question, level]) => (
              <li key={who}>
                <span>{who}</span>
                <Link to="/learn" state={{ ask: question, level }}>{question}</Link>
              </li>
            ))}
          </ul>
        </section>
      </main>

      <footer>
        <Logo />
        <p>
          Kanakku is your friend and still,
          Questions are answered by Google's Gemini or Groq. so leave out names and other
          personal details. It can still make mistakes, so check anything important.
        </p>
      </footer>
    </div>
  );
}
