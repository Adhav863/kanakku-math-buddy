import { getOwnKey } from "./ownKey";
import type { ChatReply, Conversation, Message, TopicProgress, User } from "./types";

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

// The login cookie is sent automatically, because the API is on the same address.
async function request<T>(method: string, path: string, body?: unknown, headers: Record<string, string> = {}): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, {
      method,
      headers: body === undefined ? headers : { "Content-Type": "application/json", ...headers },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError("Can't reach the server. Check your connection and try again.", 0);
  }
  if (res.status === 204) return undefined as T;
  const data: unknown = await res.json().catch(() => null);
  if (!res.ok) throw new ApiError(errorText(data, res.status), res.status);
  return data as T;
}

function errorText(data: unknown, status: number): string {
  const detail = (data as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  // FastAPI sends a list when a field is invalid.
  if (Array.isArray(detail) && detail.some((d) => d?.loc?.includes("email"))) return "Enter a valid email address.";
  return status >= 500 ? "Can't reach the server. Is FastAPI running?" : "Something in that request wasn't valid.";
}

export const api = {
  me: () => request<User>("GET", "/auth/me"),
  guest: () => request<User>("POST", "/auth/guest"),
  signup: (email: string, password: string) => request<User>("POST", "/auth/signup", { email, password }),
  login: (email: string, password: string) => request<User>("POST", "/auth/login", { email, password }),
  logout: () => request<void>("POST", "/auth/logout"),
  deleteAccount: (password: string) => request<void>("POST", "/auth/delete-account", { password }),

  chat: (message: string, conversation_id: string | null, class_level: number | null) => {
    const key = getOwnKey();
    return request<ChatReply>("POST", "/chat", { message, conversation_id, class_level }, key ? { "X-Gemini-Key": key } : {});
  },
  conversations: () => request<Conversation[]>("GET", "/conversations"),
  conversation: (id: string) => request<Conversation & { messages: Message[] }>("GET", `/conversations/${id}`),
  rename: (id: string, title: string) => request<void>("PATCH", `/conversations/${id}`, { title }),
  remove: (id: string) => request<void>("DELETE", `/conversations/${id}`),

  progress: () => request<TopicProgress[]>("GET", "/progress"),
  topics: () => request<Record<string, string[]>>("GET", "/topics"),
};
