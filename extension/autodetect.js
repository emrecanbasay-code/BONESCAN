// BoneScan otomatik alan seçimi ve köşe yazısı karartma.
// Model kullanmaz: röntgen gri tonlu ve dokulu, PACS arayüzü ise renkli ya da düz
// olduğu için ekran görüntüsündeki en büyük dokulu gri bölge röntgen kabul edilir.
// Fonksiyonlar {data, width, height} biçimindeki RGBA görüntülerle çalışır
// (ImageData ile uyumlu); hem eklentide hem Node testlerinde kullanılır.
(() => {
  const ANALYSIS_WIDTH = 360; // tespit bu genişliğe küçültülmüş görüntüde yapılır
  const GRAY_MAX_SAT = 24; // max(R,G,B) - min(R,G,B) bundan küçükse gri sayılır
  const MIN_LUM = 32; // daha koyu pikseller zemin (siyah) sayılır
  const MIN_AREA_FRAC = 0.06; // ekranın en az %6'sı
  const PANEL_MAX_FRAC = 0.4; // sol panel en fazla ekranın bu kadarı
  const TOOLBAR_MAX_FRAC = 0.2; // araç çubuğu en fazla ekranın bu kadarı
  const EDGE_MIN = 6; // kenar sayılacak parlaklık farkı
  const EDGE_SPAN_FRAC = 0.6; // panel/araç çubuğu kenarı ekranın en az bu kadarı boyunca uzanır
  const TEXT_BG_MAX_LUM = 80; // yazı sayılacak parlak lekenin zemini en fazla bu kadar açık
  const UNIFORM_TOL = 6; // kenarın arayüz tarafı: ortancaya bu kadar yakın pikseller
  const UNIFORM_SHARE = 0.75; // ...en az bu oranda olmalı
  const EDGE_TRIM_FRAC = 0.01; // bundan az dolu kenar satır/sütunları kırpılır

  // Alan ortalamasıyla küçültür; tespit için yeterli ve hızlı.
  function downscale(img, targetW) {
    const s = Math.max(1, img.width / targetW);
    const w = Math.max(1, Math.round(img.width / s));
    const h = Math.max(1, Math.round(img.height / s));
    const out = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      const y0 = Math.floor(y * s), y1 = Math.max(y0 + 1, Math.floor((y + 1) * s));
      for (let x = 0; x < w; x++) {
        const x0 = Math.floor(x * s), x1 = Math.max(x0 + 1, Math.floor((x + 1) * s));
        let r = 0, g = 0, b = 0, n = 0;
        for (let yy = y0; yy < y1 && yy < img.height; yy++) {
          let p = (yy * img.width + x0) * 4;
          for (let xx = x0; xx < x1 && xx < img.width; xx++, p += 4) {
            r += img.data[p]; g += img.data[p + 1]; b += img.data[p + 2]; n++;
          }
        }
        const q = (y * w + x) * 4;
        out[q] = r / n; out[q + 1] = g / n; out[q + 2] = b / n; out[q + 3] = 255;
      }
    }
    return { data: out, width: w, height: h, scale: s };
  }

  function dilate(mask, w, h, r) {
    // Ayrılabilir kare genişletme (önce yatay, sonra dikey)
    const tmp = new Uint8Array(w * h), out = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      let run = -1;
      for (let x = 0; x < w; x++) if (mask[y * w + x]) run = x; else if (run >= 0 && x - run <= r) tmp[y * w + x] = 1;
      run = -1;
      for (let x = w - 1; x >= 0; x--) {
        if (mask[y * w + x]) { run = x; tmp[y * w + x] = 1; } else if (run >= 0 && run - x <= r) tmp[y * w + x] = 1;
      }
    }
    for (let x = 0; x < w; x++) {
      let run = -1;
      for (let y = 0; y < h; y++) if (tmp[y * w + x]) { run = y; out[y * w + x] = 1; } else if (run >= 0 && y - run <= r) out[y * w + x] = 1;
      run = -1;
      for (let y = h - 1; y >= 0; y--) if (tmp[y * w + x]) run = y; else if (run >= 0 && run - y <= r) out[y * w + x] = 1;
    }
    return out;
  }

  // 4-komşuluklu bağlı bileşenler; her biri için alan ve sınır kutusu döner.
  function components(mask, w, h) {
    const label = new Int32Array(w * h).fill(-1);
    const comps = [];
    const stack = new Int32Array(w * h);
    for (let i = 0; i < w * h; i++) {
      if (!mask[i] || label[i] >= 0) continue;
      const id = comps.length;
      let sp = 0, area = 0, x0 = w, y0 = h, x1 = 0, y1 = 0;
      stack[sp++] = i; label[i] = id;
      while (sp) {
        const p = stack[--sp], x = p % w, y = (p / w) | 0;
        area++;
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        if (x > 0 && mask[p - 1] && label[p - 1] < 0) { label[p - 1] = id; stack[sp++] = p - 1; }
        if (x < w - 1 && mask[p + 1] && label[p + 1] < 0) { label[p + 1] = id; stack[sp++] = p + 1; }
        if (y > 0 && mask[p - w] && label[p - w] < 0) { label[p - w] = id; stack[sp++] = p - w; }
        if (y < h - 1 && mask[p + w] && label[p + w] < 0) { label[p + w] = id; stack[sp++] = p + w; }
      }
      comps.push({ id, area, x0, y0, x1, y1 });
    }
    return { label, comps };
  }

  /**
   * Ekran görüntüsünde röntgenin kapladığı dikdörtgeni önerir.
   * PACS düzeni varsayımı: solda küçük resim paneli, üstte araç çubuğu, kalan alanda
   * siyah zemin üzerinde röntgen.
   * 1) Panelin sağ kenarı: ekranın sol %40'ında, yüksekliğin çoğu boyunca uzanan en sağdaki
   *    dikey kenar. Araç çubuğunun alt kenarı: üst %20'de en alttaki uzun yatay kenar.
   * 2) Kalan alanda siyah olmayan gri piksellerin (ince yazılar açma işlemiyle silinmiş
   *    olarak) sınır kutusu röntgendir.
   * Dönüş: {x, y, w, h} (girdi pikseli cinsinden) ya da bulunamazsa null.
   */
  function suggestRect(img) {
    const small = downscale(img, ANALYSIS_WIDTH);
    const { data, width: w, height: h, scale } = small;
    const n = w * h;
    const lum = new Float32Array(n);
    const mask = new Uint8Array(n);
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      const r = data[p], g = data[p + 1], b = data[p + 2];
      lum[i] = 0.299 * r + 0.587 * g + 0.114 * b;
      mask[i] = Math.max(r, g, b) - Math.min(r, g, b) <= GRAY_MAX_SAT && lum[i] >= MIN_LUM ? 1 : 0;
    }
    // 1) Uzun dikey ve yatay arayüz kenarları. Kenarın panel tarafı düz renkli olmalı;
    // röntgenin kendi düz kenarları (ör. kolimasyon sınırı) böylece panel sanılmaz.
    const uniformAt = (k, vertical) => {
      if (k < 0) return false;
      const m = vertical ? h : w;
      const vals = new Float32Array(m);
      for (let t = 0; t < m; t++) vals[t] = vertical ? lum[t * w + k] : lum[k * w + t];
      const med = Float32Array.from(vals).sort()[m >> 1];
      let near = 0;
      for (let t = 0; t < m; t++) if (Math.abs(vals[t] - med) <= UNIFORM_TOL) near++;
      return near >= UNIFORM_SHARE * m;
    };
    let left = 0, top = 0;
    for (let x = 1; x < Math.round(w * PANEL_MAX_FRAC); x++) {
      let c = 0;
      for (let y = 0; y < h; y++) if (Math.abs(lum[y * w + x + 1] - lum[y * w + x - 1]) >= EDGE_MIN) c++;
      if (c >= EDGE_SPAN_FRAC * h && uniformAt(x - 2, true)) left = x + 1;
    }
    for (let y = 1; y < Math.round(h * TOOLBAR_MAX_FRAC); y++) {
      let c = 0;
      for (let x = left; x < w; x++) if (Math.abs(lum[(y + 1) * w + x] - lum[(y - 1) * w + x]) >= EDGE_MIN) c++;
      if (c >= EDGE_SPAN_FRAC * (w - left) && uniformAt(y - 2, false)) top = y + 1;
    }
    // 2) Açma (aşındır + genişlet): 1-2 piksel kalınlığındaki yazı ve çizgiler silinir
    const inv = new Uint8Array(n);
    for (let i = 0; i < n; i++) inv[i] = mask[i] ? 0 : 1;
    const er = dilate(inv, w, h, 1);
    const core = new Uint8Array(n);
    for (let i = 0; i < n; i++) core[i] = er[i] ? 0 : 1;
    const grown = dilate(core, w, h, 1);
    // Satır/sütun izdüşümü; çok az dolu kenar satırlarını (kalıntı yazı) yok say
    const colC = new Uint32Array(w), rowC = new Uint32Array(h);
    let total = 0;
    for (let y = top; y < h; y++)
      for (let x = left; x < w; x++) {
        const i = y * w + x;
        if (grown[i] && mask[i]) { colC[x]++; rowC[y]++; total++; }
      }
    if (!total) return null;
    const cut = (arr, lo, hi, minCount) => {
      let a = lo, b = hi - 1;
      while (a < b && arr[a] < minCount) a++;
      while (b > a && arr[b] < minCount) b--;
      return [a, b];
    };
    const [x0, x1] = cut(colC, left, w, Math.max(1, (h - top) * EDGE_TRIM_FRAC));
    const [y0, y1] = cut(rowC, top, h, Math.max(1, (w - left) * EDGE_TRIM_FRAC));
    if ((x1 - x0 + 1) * (y1 - y0 + 1) < MIN_AREA_FRAC * n) return null;
    const X0 = Math.round(x0 * scale), Y0 = Math.round(y0 * scale);
    return {
      x: X0, y: Y0,
      w: Math.min(img.width, Math.round((x1 + 1) * scale)) - X0,
      h: Math.min(img.height, Math.round((y1 + 1) * scale)) - Y0,
    };
  }

  /**
   * Kırpılmış görüntüdeki yazı ve işaretleri yerinde siyaha boyar:
   *  - renkli pikseller (sarı/yeşil PACS yazıları, ölçüm çizgileri): röntgen gri olduğu için hepsi
   *  - üst ve alt şeritlerdeki küçük parlak bileşenler (beyaz hasta adı, tarih vb.)
   * Dönüş: karartılan piksel sayısı.
   */
  function maskOverlays(img) {
    const { data, width: w, height: h } = img;
    const n = w * h;
    const colored = new Uint8Array(n), bright = new Uint8Array(n);
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      const r = data[p], g = data[p + 1], b = data[p + 2];
      if (Math.max(r, g, b) - Math.min(r, g, b) > 48) colored[i] = 1;
      else if (0.299 * r + 0.587 * g + 0.114 * b > 190) bright[i] = 1;
    }
    const kill = new Uint8Array(n);
    const fillBox = (c, m) => {
      for (let y = Math.max(0, c.y0 - m); y <= Math.min(h - 1, c.y1 + m); y++)
        for (let x = Math.max(0, c.x0 - m); x <= Math.min(w - 1, c.x1 + m); x++) kill[y * w + x] = 1;
    };
    // Renkli işaretler: harf şekli okunmasın diye kelime kutusunun tamamı karartılır.
    // Büyük kutular (uzun ölçüm çizgileri) için yalnız çizginin çevresi karartılır.
    const colDil = dilate(colored, w, h, 2);
    const colWords = dilateH(colored, w, h, Math.max(4, Math.round(h * 0.015)));
    const colComps = components(colWords, w, h);
    for (const c of colComps.comps) {
      if ((c.x1 - c.x0 + 1) * (c.y1 - c.y0 + 1) <= 0.02 * n) fillBox(c, 3);
      else for (let y = c.y0; y <= c.y1; y++)
        for (let x = c.x0; x <= c.x1; x++) { const i = y * w + x; if (colComps.label[i] === c.id && colDil[i]) kill[i] = 1; }
    }

    // Parlak yazı: yalnız üst/alt %22'lik şeritlerde, yüksekliği küçük bileşenler.
    // Harfleri kelimeye birleştirmek için yatayda geniş, dikeyde dar genişletme.
    const band = Math.round(h * 0.22);
    const maxGlyphH = Math.max(28, Math.round(h * 0.045));
    const zone = new Uint8Array(n);
    for (let y = 0; y < h; y++) {
      if (y >= band && y < h - band) continue;
      for (let x = 0; x < w; x++) zone[y * w + x] = bright[y * w + x];
    }
    const words = dilateH(zone, w, h, Math.max(3, Math.round(maxGlyphH * 0.35)));
    const { comps } = components(words, w, h);
    for (const c of comps) {
      const ch = c.y1 - c.y0 + 1;
      if (ch > maxGlyphH || c.area < 6) continue;
      // Yazı koyu zemin üzerindedir; kemik içindeki parlak noktalar ise açık gri dokuyla
      // çevrilidir. Kutudaki parlak olmayan piksellerin ortalaması yüksekse karartma.
      let bgSum = 0, bgN = 0;
      for (let y = c.y0; y <= c.y1; y++)
        for (let x = c.x0; x <= c.x1; x++) {
          const i = y * w + x;
          if (bright[i]) continue;
          const p = i * 4;
          bgSum += 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2]; bgN++;
        }
      if (bgN && bgSum / bgN > TEXT_BG_MAX_LUM) continue;
      fillBox(c, 3);
    }
    let count = 0;
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      if (!kill[i]) continue;
      data[p] = data[p + 1] = data[p + 2] = 0; count++;
    }
    return count;
  }

  function dilateH(mask, w, h, r) {
    const out = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      let last = -1e9;
      for (let x = 0; x < w; x++) { if (mask[y * w + x]) last = x; if (x - last <= r) out[y * w + x] = 1; }
      last = 1e9;
      for (let x = w - 1; x >= 0; x--) { if (mask[y * w + x]) last = x; if (last - x <= r) out[y * w + x] = 1; }
    }
    return out;
  }

  globalThis.BoneScanDetect = { suggestRect, maskOverlays };
})();
