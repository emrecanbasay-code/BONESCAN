// Ortak ayarlar (background ve options sayfası kullanır)
export const DEFAULTS = { apiUrl: "", apiKey: "", conf: 0.05, tiles: false, clf: true, autoSelect: true, maskText: true };

export const LOCAL_URL = "http://127.0.0.1:7860";

export async function getSettings() {
  const s = await chrome.storage.sync.get(DEFAULTS);
  s.apiUrl = (s.apiUrl || "").trim().replace(/\/+$/, "");
  return s;
}

// İstek başlıkları. ngrok, tarayıcı isteklerine bu başlık yoksa uyarı sayfası döndürür.
export function apiHeaders(apiUrl, apiKey) {
  const headers = {};
  if (apiKey) headers["X-API-Key"] = apiKey;
  if (/\.ngrok[\w-]*\.\w+$/.test(new URL(apiUrl).hostname)) headers["ngrok-skip-browser-warning"] = "1";
  return headers;
}

// Tünel kapalıysa yanıtı BoneScan değil ngrok verir.
export function tunnelError(res) {
  return res.headers.get("ngrok-error-code")
    ? "Evdeki BoneScan'e ulaşılamadı. Bilgisayar ve BoneScan penceresi açık mı? (" + res.headers.get("ngrok-error-code") + ")"
    : "";
}

export function originPattern(apiUrl) {
  const u = new URL(apiUrl);
  return `${u.protocol}//${u.hostname}/*`;
}
