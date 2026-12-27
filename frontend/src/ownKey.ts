// A user's own Gemini key. sessionStorage belongs to one tab and is cleared when
// the tab closes. Our server uses the key for each question and never saves it.
const NAME = "gemini_key";
let memory = ""; // used when the browser blocks storage

export function getOwnKey(): string {
  try {
    return sessionStorage.getItem(NAME) ?? memory;
  } catch {
    return memory;
  }
}

export function setOwnKey(key: string): void {
  memory = key;
  try {
    if (key) sessionStorage.setItem(NAME, key);
    else sessionStorage.removeItem(NAME);
  } catch {
    // It still works until the page is refreshed.
  }
}
