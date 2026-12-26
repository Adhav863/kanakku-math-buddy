// A random id kept in this browser stands in for a login.
function loadStudentId() {
  try {
    let id = localStorage.getItem("student_id");
    if (!id) {
      id = newId();
      localStorage.setItem("student_id", id);
    }
    return id;
  } catch {
    return newId();
  }
}

export function newId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");
}

export const studentId = loadStudentId();

async function request(path, options) {
  let res;
  try {
    res = await fetch(path, options);
  } catch {
    throw new Error("Can't reach the server. Is FastAPI running?");
  }
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    throw new Error(typeof data?.detail === "string" ? data.detail : `The server returned an error (${res.status}).`);
  }
  return data;
}

export const sendMessage = (sessionId, message) =>
  request("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ student_id: studentId, session_id: sessionId, message }),
  });

export const getProgress = () => request(`/api/progress/${studentId}`);
