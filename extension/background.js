import { getSettings, originPattern } from "./settings.js";

const REQUEST_TIMEOUT_MS = 210000; // Claude, GPT ve Gemini aynı anda okur, en çok ~190 sn bekletebilir

chrome.runtime.onInstalled.addListener(async ({ reason }) => {
  if (reason === "install") {
    const { apiUrl } = await getSettings();
    if (!apiUrl) chrome.runtime.openOptionsPage();
  }
});

chrome.action.onClicked.addListener(async (tab) => {
  const { apiUrl, autoSelect, maskText } = await getSettings();
  if (!apiUrl) {
    chrome.runtime.openOptionsPage();
    return;
  }
  try {
    const dataUrl = await chrome.tabs.captureVisibleTab(tab.windowId, { format: "png" });
    await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["autodetect.js", "content.js"] });
    await chrome.tabs.sendMessage(tab.id, { type: "bonescan:start", dataUrl, autoSelect, maskText });
  } catch (err) {
    console.error("BoneScan yakalama hatası", err);
    flashBadge("!");
  }
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.type === "bonescan:analyze") {
    analyze(msg.imageDataUrl)
      .then((result) => sendResponse({ ok: true, result }))
      .catch((err) => sendResponse({ ok: false, error: String(err.message || err) }));
    return true; // asenkron yanıt
  }
  if (msg?.type === "bonescan:openOptions") {
    chrome.runtime.openOptionsPage();
  }
  return false;
});

async function analyze(imageDataUrl) {
  const { apiUrl, apiKey, conf, tiles, clf, llm } = await getSettings();
  if (!apiUrl) throw new Error("API adresi ayarlanmamış. Eklenti ayarlarından girin.");

  const granted = await chrome.permissions.contains({ origins: [originPattern(apiUrl)] });
  if (!granted) throw new Error("Bu API adresine erişim izni yok. Ayarlar sayfasında Kaydet'e basıp izin verin.");

  const form = new FormData();
  form.append("image", dataUrlToBlob(imageDataUrl), "capture.png");
  form.append("conf", String(conf));
  form.append("tiles", tiles ? "true" : "false");
  form.append("clf", clf ? "true" : "false");
  form.append("llm", llm ? "true" : "false");

  const headers = {};
  if (apiKey) headers["X-API-Key"] = apiKey;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  let res;
  try {
    res = await fetch(`${apiUrl}/predict`, { method: "POST", body: form, headers, signal: controller.signal });
  } catch (err) {
    if (err.name === "AbortError") throw new Error("Sunucu zamanında yanıt vermedi. Tekrar deneyin.");
    if (/^https?:\/\/(127\.0\.0\.1|localhost)/.test(apiUrl))
      throw new Error("BoneScan bu bilgisayarda çalışmıyor. Proje klasöründeki yerel_baslat.bat dosyasını çalıştırın.");
    throw new Error("Sunucuya ulaşılamadı. İnternet/hastane ağı erişimini ve API adresini kontrol edin.");
  } finally {
    clearTimeout(timer);
  }

  if (!res.ok) {
    let detail = "";
    try { detail = (await res.json()).detail || ""; } catch (_) { /* yoksay */ }
    if (res.status === 401) throw new Error("API anahtarı hatalı. Ayarları kontrol edin.");
    if (res.status === 503 || res.status === 502)
      throw new Error("Sunucu uyanıyor olabilir. Birkaç saniye sonra tekrar deneyin.");
    throw new Error(detail ? `Sunucu hatası: ${detail}` : `Sunucu hatası (${res.status})`);
  }
  return await res.json();
}

function dataUrlToBlob(dataUrl) {
  const [head, b64] = dataUrl.split(",");
  const mime = head.match(/data:(.*?);/)[1];
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type: mime });
}

function flashBadge(text) {
  chrome.action.setBadgeBackgroundColor({ color: "#dc3545" });
  chrome.action.setBadgeText({ text });
  setTimeout(() => chrome.action.setBadgeText({ text: "" }), 4000);
}
