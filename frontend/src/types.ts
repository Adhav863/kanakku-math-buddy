// These match what the FastAPI routes return.
export interface User {
  email: string | null; // null for a guest
  guest: boolean;
  messages_left: number | null; // only guests have a daily limit
}

export interface Conversation {
  id: string;
  title: string;
  class_level: number | null;
}

export interface Source {
  n: number;
  source: string;
  text: string;
}

export interface Step {
  tool: string;
  args: Record<string, unknown>;
  result: Record<string, unknown>;
}

export interface Message {
  role: "user" | "model";
  text: string;
  steps: Step[];
  sources: Source[];
}

export interface ChatReply {
  conversation: Conversation;
  text: string;
  steps: Step[];
  sources: Source[];
  messages_left: number | null;
}

export interface TopicProgress {
  topic: string;
  attempts: number;
  mastery: number;
}
