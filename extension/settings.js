// Ortak ayarlar (background ve options sayfası kullanır)
export const DEFAULTS = { apiUrl: "", apiKey: "", conf: 0.05, tiles: false, clf: true, autoSelect: true, maskText: true };

export async function getSettings() {
  const s = await chrome.storage.sync.get(DEFAULTS);
  s.apiUrl = (s.apiUrl || "").trim().replace(/\/+$/, "");
  return s;
}

export function originPattern(apiUrl) {
  const u = new URL(apiUrl);
  return `${u.protocol}//${u.hostname}/*`;
}
