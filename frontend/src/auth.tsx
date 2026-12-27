import { createContext, type ReactNode, useContext, useEffect, useMemo, useState } from "react";
import { api } from "./client";
import type { User } from "./types";

interface Auth {
  user: User | null | undefined; // undefined while we are still checking
  setUser: (user: User | null) => void;
}

const AuthContext = createContext<Auth | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>();
  useEffect(() => {
    api.me().then(setUser, () => setUser(null));
  }, []);
  const value = useMemo(() => ({ user, setUser }), [user]);
  return <AuthContext value={value}>{children}</AuthContext>;
}

export function useAuth(): Auth {
  const auth = useContext(AuthContext);
  if (!auth) throw new Error("useAuth needs AuthProvider");
  return auth;
}
