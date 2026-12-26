import { DEFAULTS, LOCAL_URL, getSettings, originPattern } from "./settings.js";

const CONF_OPTIONS = [0.05, 0.1, 0.15, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95];
const $ = (id) => document.getElementById(id);

function say(text, ok) {
  $("msg").textContent = text;
  $("msg").className = ok ? "ok" : "bad";
}

function readForm() {
  return {
    apiUrl: $("apiUrl").value.trim().replace(/\/+$/, ""),
    apiKey: $("apiKey").value.trim(),
    conf: parseFloat($("conf").value),
    tiles: $("tiles").checked,
    clf: $("clf").checked,
    llm: $("llm").checked,
    autoSelect: $("autoSelect").checked,
    maskText: $("maskText").checked,
  };
}

async function ensurePermission(apiUrl) {
  const origins = [originPattern(apiUrl)];
  if (await chrome.permissions.contains({ origins })) return true;
  return await chrome.permissions.request({ origins });
}

async function init() {
  for (const v of CONF_OPTIONS) {
    const o = document.createElement("option");
    o.value = String(v);
    o.textContent = v.toFixed(2);
    $("conf").appendChild(o);
  }
  const s = await getSettings();
  $("apiUrl").value = s.apiUrl;
  $("apiKey").value = s.apiKey;
  $("conf").value = String(s.conf ?? DEFAULTS.conf);
  $("tiles").checked = s.tiles ?? DEFAULTS.tiles;
  $("clf").checked = s.clf ?? DEFAULTS.clf;
  $("llm").checked = s.llm ?? DEFAULTS.llm;
  $("autoSelect").checked = s.autoSelect ?? DEFAULTS.autoSelect;
  $("maskText").checked = s.maskText ?? DEFAULTS.maskText;
}

$("local").addEventListener("click", () => {
  $("apiUrl").value = LOCAL_URL;
  $("apiKey").value = "";
  say("Yerel adres yazıldı. Kaydet'e basın.", true);
});

$("save").addEventListener("click", async () => {
  const s = readForm();
  try { new URL(s.apiUrl); } catch (_) { return say("Geçerli bir adres girin (https://...).", false); }
  if (!(await ensurePermission(s.apiUrl))) return say("Bu adrese erişim izni verilmedi.", false);
  await chrome.storage.sync.set(s);
  say("Kaydedildi.", true);
});

$("test").addEventListener("click", async () => {
  const s = readForm();
  try { new URL(s.apiUrl); } catch (_) { return say("Geçerli bir adres girin (https://...).", false); }
  if (!(await ensurePermission(s.apiUrl))) return say("Bu adrese erişim izni verilmedi.", false);
  say("Test ediliyor…", true);
  try {
    const res = await fetch(`${s.apiUrl}/health`, { headers: s.apiKey ? { "X-API-Key": s.apiKey } : {} });
    if (res.status === 401) return say("Sunucuya ulaşıldı ama API anahtarı hatalı.", false);
    if (!res.ok) return say(`Sunucu yanıtı: ${res.status}. Sunucu uyanıyor olabilir, biraz sonra tekrar deneyin.`, false);
    const j = await res.json();
    let text = j.model_loaded ? "Bağlantı başarılı, model hazır." : "Bağlantı başarılı, model yükleniyor.";
    if (j.classifier_loaded === false) text += " İkinci görüş bu sunucuda kapalı.";
    else if (j.classifier_loaded && !j.heatmap) text += " İkinci görüş hazır, ısı haritası kapalı.";
    if (j.locator_loaded) text += " İkinci yer gösterici (Faster R-CNN) hazır.";
    const names = { claude: "Claude", gpt: "GPT", gemini: "Gemini" };
    if (j.readers?.length) text += ` Dış okuyucular: ${j.readers.map((n) => names[n] || n).join(", ")}.`;
    else if (s.llm && j.readers_blocked) text += " Dış okuyucular kapalı: sunucuda BONESCAN_API_KEY ayarlanmalı.";
    else if (s.llm) text += " Dış okuyucular kapalı: sunucuda API anahtarı yok.";
    say(text, true);
  } catch (_) {
    say("Sunucuya ulaşılamadı. Adresi ve ağ erişimini kontrol edin.", false);
  }
});

init();
