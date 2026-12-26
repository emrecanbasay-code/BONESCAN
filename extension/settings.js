// Ortak ayarlar (background ve options sayfası kullanır)
export const DEFAULTS = { apiUrl: "", apiKey: "", conf: 0.05, tiles: false, clf: true, llm: false, autoSelect: true, maskText: true };

export const LOCAL_URL = "http://127.0.0.1:7860";

export async function getSettings() {
  const s = await chrome.storage.sync.get(DEFAULTS);
  s.apiUrl = (s.apiUrl || "").trim().replace(/\/+$/, "");
  return s;
}

export function originPattern(apiUrl) {
  const u = new URL(apiUrl);
  return `${u.protocol}//${u.hostname}/*`;
}
