// BoneScan içerik betiği: dondurulmuş ekran görüntüsü üzerinde alan seçtirir,
// seçilen alanı kırpar, analiz için arka plana gönderir ve sonucu gösterir.
(() => {
  if (window.__bonescanLoaded) return;
  window.__bonescanLoaded = true;

  const MIN_SELECTION = 24; // CSS piksel
  let host = null;
  let shot = null; // ImageBitmap (tam ekran görüntüsü)

  chrome.runtime.onMessage.addListener((msg) => {
    if (msg?.type === "bonescan:start") start(msg.dataUrl);
  });

  async function start(dataUrl) {
    close();
    shot = await createImageBitmap(dataUrlToBlob(dataUrl));
    buildUi();
    showSelector();
  }

  // ---------- UI iskeleti ----------
  function buildUi() {
    host = document.createElement("div");
    host.style.cssText = "all:initial;position:fixed;inset:0;z-index:2147483647;";
    const root = host.attachShadow({ mode: "closed" });
    root.innerHTML = `
      <style>
        :host { all: initial; }
        * { box-sizing: border-box; font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
        .stage { position: fixed; inset: 0; cursor: crosshair; user-select: none; }
        canvas.bg { position: absolute; inset: 0; width: 100vw; height: 100vh; }
        .dim { position: absolute; inset: 0; background: rgba(0,0,0,.45); }
        .sel { position: absolute; border: 2px solid #4da3ff; box-shadow: 0 0 0 9999px rgba(0,0,0,.45); display: none; }
        .hint { position: fixed; top: 16px; left: 50%; transform: translateX(-50%); background: #0b1f3a; color: #fff;
                padding: 10px 16px; border-radius: 10px; font-size: 14px; box-shadow: 0 4px 16px rgba(0,0,0,.35); white-space: nowrap; }
        .hint b { color: #8cc4ff; font-weight: 600; }
        .panel { position: fixed; top: 16px; right: 16px; bottom: 16px; width: min(520px, calc(100vw - 32px));
                 background: #fff; color: #212529; border-radius: 14px; box-shadow: 0 8px 32px rgba(0,0,0,.4);
                 display: flex; flex-direction: column; overflow: hidden; cursor: default; }
        .head { background: #004a99; color: #fff; padding: 12px 16px; display: flex; align-items: center; gap: 8px; }
        .head h2 { margin: 0; font-size: 16px; font-weight: 600; flex: 1; }
        .x { background: transparent; border: 0; color: #fff; font-size: 22px; cursor: pointer; line-height: 1; }
        .body { padding: 14px 16px; overflow: auto; flex: 1; }
        .status { font-size: 18px; font-weight: 700; margin: 0 0 8px; }
        .pos { color: #c62828; } .neg { color: #2e7d32; }
        .meta { color: #6c757d; font-size: 13px; margin-bottom: 10px; }
        .result { width: 100%; border-radius: 8px; background: #111; display: block; }
        table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }
        th, td { text-align: left; padding: 6px 4px; border-bottom: 1px solid #e9ecef; }
        .foot { padding: 10px 16px; border-top: 1px solid #e9ecef; display: flex; gap: 8px; align-items: center; }
        .foot small { color: #6c757d; flex: 1; font-size: 11px; }
        button.btn { background: #004a99; color: #fff; border: 0; border-radius: 8px; padding: 8px 14px; font-size: 13px;
                     font-weight: 600; cursor: pointer; }
        button.btn.sec { background: #e9ecef; color: #212529; }
        .spin { width: 36px; height: 36px; border: 4px solid #dee2e6; border-top-color: #004a99; border-radius: 50%;
                animation: r 0.9s linear infinite; margin: 40px auto 12px; }
        @keyframes r { to { transform: rotate(360deg); } }
        .center { text-align: center; color: #495057; }
        .err { color: #c62828; font-weight: 600; }
        .warn { background: #fff8e1; border: 1px solid #ffe08a; color: #7a5a00; border-radius: 8px; padding: 8px 10px;
                font-size: 13px; margin-bottom: 10px; line-height: 1.4; }
      </style>
      <div class="stage">
        <canvas class="bg"></canvas>
        <div class="dim"></div>
        <div class="sel"></div>
        <div class="hint"><b>Röntgen alanını</b> fareyle seçin · <b>Enter</b>: tüm ekran · <b>Esc</b>: iptal</div>
      </div>`;
    host.__root = root;
    (document.body || document.documentElement).appendChild(host);

    const canvas = root.querySelector("canvas.bg");
    canvas.width = shot.width;
    canvas.height = shot.height;
    canvas.getContext("2d").drawImage(shot, 0, 0);

    document.addEventListener("keydown", onKey, true);
  }

  function $(sel) { return host.__root.querySelector(sel); }

  function onKey(e) {
    if (!host) return;
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(); }
    if (e.key === "Enter" && selecting) {
      e.preventDefault(); e.stopPropagation();
      finishSelection({ x: 0, y: 0, w: window.innerWidth, h: window.innerHeight });
    }
  }

  // ---------- Alan seçimi ----------
  let selecting = false;

  function showSelector() {
    selecting = true;
    const stage = $(".stage");
    const sel = $(".sel");
    const dim = $(".dim");
    let startPt = null;

    const rectFrom = (a, b) => ({
      x: Math.min(a.x, b.x), y: Math.min(a.y, b.y),
      w: Math.abs(a.x - b.x), h: Math.abs(a.y - b.y),
    });

    stage.onmousedown = (e) => {
      if (!selecting || e.button !== 0) return;
      e.preventDefault();
      startPt = { x: e.clientX, y: e.clientY };
      sel.style.display = "block";
      dim.style.display = "none";
      place(sel, { x: startPt.x, y: startPt.y, w: 0, h: 0 });
    };
    stage.onmousemove = (e) => {
      if (!startPt) return;
      place(sel, rectFrom(startPt, { x: e.clientX, y: e.clientY }));
    };
    stage.onmouseup = (e) => {
      if (!startPt) return;
      const r = rectFrom(startPt, { x: e.clientX, y: e.clientY });
      startPt = null;
      if (r.w < MIN_SELECTION || r.h < MIN_SELECTION) {
        sel.style.display = "none";
        dim.style.display = "block";
        return;
      }
      finishSelection(r);
    };
  }

  function place(el, r) {
    el.style.left = r.x + "px"; el.style.top = r.y + "px";
    el.style.width = r.w + "px"; el.style.height = r.h + "px";
  }

  async function finishSelection(r) {
    selecting = false;
    $(".hint").style.display = "none";
    $(".stage").style.cursor = "default";
    showPanel(`<div class="spin"></div><p class="center">Analiz ediliyor…</p>`);

    try {
      const imageDataUrl = await crop(r);
      const resp = await chrome.runtime.sendMessage({ type: "bonescan:analyze", imageDataUrl });
      if (!host) return; // kullanıcı kapattı
      if (!resp?.ok) throw new Error(resp?.error || "Bilinmeyen hata");
      renderResult(resp.result);
    } catch (err) {
      if (!host) return;
      showPanel(`<p class="err">Analiz yapılamadı</p><p>${escapeHtml(err.message || String(err))}</p>`, true);
    }
  }

  async function crop(r) {
    // Ekran görüntüsü cihaz pikseli cinsinden; CSS pikseline oranla
    const sx = shot.width / window.innerWidth;
    const sy = shot.height / window.innerHeight;
    const x = Math.max(0, Math.round(r.x * sx));
    const y = Math.max(0, Math.round(r.y * sy));
    const w = Math.min(shot.width - x, Math.round(r.w * sx));
    const h = Math.min(shot.height - y, Math.round(r.h * sy));
    const c = new OffscreenCanvas(w, h);
    c.getContext("2d").drawImage(shot, x, y, w, h, 0, 0, w, h);
    const blob = await c.convertToBlob({ type: "image/png" });
    return await blobToDataUrl(blob);
  }

  // ---------- Sonuç paneli ----------
  function showPanel(bodyHtml, withRetry = false) {
    let panel = $(".panel");
    if (!panel) {
      panel = document.createElement("div");
      panel.className = "panel";
      panel.addEventListener("mousedown", (e) => e.stopPropagation());
      $(".stage").appendChild(panel);
    }
    panel.innerHTML = `
      <div class="head"><h2>🦴 BoneScan</h2><button class="x" title="Kapat (Esc)">×</button></div>
      <div class="body">${bodyHtml}</div>
      <div class="foot">
        <small>Tanı amaçlı değildir. Sonuçlar hekim değerlendirmesinin yerini tutmaz.</small>
        ${withRetry ? `<button class="btn sec" data-a="opts">Ayarlar</button>` : ""}
        <button class="btn sec" data-a="again">Yeniden seç</button>
        <button class="btn" data-a="close">Kapat</button>
      </div>`;
    panel.querySelector(".x").onclick = close;
    panel.querySelector('[data-a="close"]').onclick = close;
    panel.querySelector('[data-a="again"]').onclick = reselect;
    const opts = panel.querySelector('[data-a="opts"]');
    if (opts) opts.onclick = () => chrome.runtime.sendMessage({ type: "bonescan:openOptions" });
  }

  function renderResult(res) {
    const found = res.count > 0;
    const pct = (v) => (v * 100).toFixed(1) + "%";
    const where = (src) => !src || src === "full" ? "tüm görüntü" : src === "flip" ? "çevrilmiş" : `yakın çekim ${src.slice(4)}`;
    const rows = res.detections.map((d, i) =>
      `<tr><td>${i + 1}</td><td>${escapeHtml(d.label)}</td><td>${pct(d.confidence)}</td><td>${where(d.source)}</td></tr>`).join("");
    const code = res.status?.code;
    const so = res.second_opinion;
    let statusHtml;
    if (found) statusHtml = `<p class="status pos">🔴 ${res.count} olası kırık bulundu</p>`;
    else if (code === "clf_fracture") statusHtml = `<p class="status pos">🟠 Olası kırık: yeri bulunamadı</p>`;
    else if (code === "unsure") statusHtml = `<p class="status" style="color:#7a5a00">🟡 Emin değil</p>`;
    else statusHtml = `<p class="status neg">🟢 Kırık saptanmadı</p>`;
    const soText = {
      agree_fracture: "İki model de kırık diyor.",
      yolo_fracture: so && so.verdict === "unsure" ? "İkinci görüş emin değil; işaretli alana bakın." : "İkinci görüş kırığı doğrulamıyor; işaretli alana yine de bakın.",
      clf_fracture: "İkinci görüş kırık diyor ama YOLO yerini bulamadı. Tüm grafiye dikkatle bakın.",
      unsure: "YOLO kutu bulmadı, ikinci görüş emin değil. Grafiye dikkatle bakın.",
      agree_clear: "İki model de kırık bulmadı.",
    }[code] || "";
    const soHtml = so ? `<div class="${code === "clf_fracture" || code === "unsure" ? "warn" : "meta"}">
        <b>İkinci görüş (ConvNeXt):</b> kırık olasılığı %${Math.round(so.probability * 100)}. ${soText}</div>` : "";
    showPanel(`
      ${statusHtml}
      <div class="meta">${found ? `En yüksek güven: ${pct(res.max_confidence)} · ` : ""}Eşik: ${res.conf_threshold}
        · ${(res.inference_ms / 1000).toFixed(1)} sn · ${res.width}×${res.height}px${res.tta ? " · çift tarama" : ""}${res.tiles ? ` · ${res.tiles} parça` : ""}</div>
      ${soHtml}
      ${res.low_resolution ? `<div class="warn">⚠️ Görüntü ekranda küçük olduğu için düşük çözünürlükte yakalandı (${res.width}×${res.height}px).
        Sonuç güvenilir olmayabilir. PACS'ta görüntüyü büyütüp (tam ekran veya yakınlaştırma) tekrar deneyin.</div>` : ""}
      <canvas class="result"></canvas>
      ${found ? `<table><thead><tr><th>#</th><th>Sınıf</th><th>Güven</th><th>Bulunduğu tarama</th></tr></thead><tbody>${rows}</tbody></table>` : ""}`);
    // Sonuç görüntüsünü sayfanın CSP'sinden etkilenmeden canvas'a çiz
    createImageBitmap(dataUrlToBlob(res.annotated_image)).then((bmp) => {
      const c = $("canvas.result");
      if (!c) return;
      c.width = bmp.width; c.height = bmp.height;
      c.getContext("2d").drawImage(bmp, 0, 0);
    });
  }

  function reselect() {
    const panel = $(".panel");
    if (panel) panel.remove();
    $(".hint").style.display = "";
    $(".sel").style.display = "none";
    $(".dim").style.display = "block";
    $(".stage").style.cursor = "crosshair";
    selecting = true;
  }

  function close() {
    selecting = false;
    document.removeEventListener("keydown", onKey, true);
    if (host) host.remove();
    host = null;
  }

  // ---------- Yardımcılar ----------
  function dataUrlToBlob(dataUrl) {
    const [head, b64] = dataUrl.split(",");
    const mime = head.match(/data:(.*?);/)[1];
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Blob([bytes], { type: mime });
  }

  function blobToDataUrl(blob) {
    return new Promise((resolve, reject) => {
      const fr = new FileReader();
      fr.onload = () => resolve(fr.result);
      fr.onerror = reject;
      fr.readAsDataURL(blob);
    });
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }
})();
