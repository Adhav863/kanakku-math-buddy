import "@fontsource-variable/anek-latin/wdth.css";
import "@fontsource-variable/anek-tamil";
import "./styles.css";
import { lazy, Suspense } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Navigate, Route, Routes } from "react-router";
import { AuthProvider } from "./auth";
import AuthPage from "./pages/AuthPage";
import Home from "./pages/Home";

// Loaded only when needed: it brings in the maths fonts, which the front page doesn't use.
const Learn = lazy(() => import("./pages/Learn"));

createRoot(document.getElementById("root")!).render(
  <AuthProvider>
    <BrowserRouter>
      <Suspense fallback={<p className="loading">Opening your chats…</p>}>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/login" element={<AuthPage key="login" mode="login" />} />
          <Route path="/signup" element={<AuthPage key="signup" mode="signup" />} />
          <Route path="/learn/:id?" element={<Learn />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Suspense>
    </BrowserRouter>
  </AuthProvider>,
);
