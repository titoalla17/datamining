// Content script: berjalan di halaman Shopee / Tokopedia.
// - mencatat setiap halaman (termasuk perpindahan halaman SPA tanpa reload)
// - menghitung lama halaman AKTIF di layar (tab terlihat)
// - mendeteksi klik "Masukkan Keranjang" / "Beli Sekarang" / "+ Keranjang" / "Beli Langsung"
// - menampilkan kotak prediksi kecil di pojok kiri bawah
(() => {
  if (window.top !== window || window.__piK3) return;
  window.__piK3 = true;

  const TICK_MS = 5000;
  const CART_RE = /(masukkan\s+keranjang|tambah(kan)?\s+ke\s+keranjang|\+\s*keranjang|beli\s+sekarang|beli\s+langsung|add\s+to\s+cart|buy\s+now)/i;

  let pvId = null;
  let url = null;
  let pending = 0;
  let lastTick = Date.now();
  let visible = document.visibilityState === "visible";
  let alive = true;
  const strip = (u) => (u || "").split("#")[0];

  function send(msg) {
    if (!alive) return;
    try {
      chrome.runtime.sendMessage(msg).then((r) => r && render(r)).catch(() => {});
    } catch (e) {
      alive = false; // ekstensi di-reload -> script lama berhenti
      if (box) box.remove();
    }
  }

  function accumulate() {
    const now = Date.now();
    if (visible) pending += Math.min(now - lastTick, 2 * TICK_MS); // laptop sleep tidak dihitung
    lastTick = now;
  }

  function flush() {
    accumulate();
    if (pvId && pending > 0) {
      send({ type: "tick", pv_id: pvId, url, title: document.title, delta: Math.round(pending) });
    }
    pending = 0;
  }

  function pageview() {
    flush();
    url = location.href;
    pvId = crypto.randomUUID();
    send({ type: "pageview", pv_id: pvId, url, title: document.title, referrer: document.referrer });
  }

  // Shopee/Tokopedia adalah SPA: URL berubah tanpa reload -> cek tiap detik
  setInterval(() => {
    if (strip(location.href) !== strip(url)) { pageview(); return; }
    accumulate();
    if (pending >= TICK_MS) flush();
  }, 1000);

  document.addEventListener("visibilitychange", () => {
    accumulate();
    visible = document.visibilityState === "visible";
    if (!visible) flush();
  });
  window.addEventListener("pagehide", flush);

  document.addEventListener("click", (e) => {
    const el = e.target.closest && e.target.closest("button, a, [role='button'], [class*='btn'], [class*='button']");
    if (!el) return;
    const text = (el.innerText || el.getAttribute("aria-label") || "").trim().slice(0, 80);
    if (CART_RE.test(text)) send({ type: "cart_click", pv_id: pvId, url, title: document.title });
  }, true);

  // ---------------- kotak prediksi ----------------
  let box = null, shadow = null, collapsed = false;

  function ensureBox() {
    if (box) return;
    box = document.createElement("div");
    box.id = "pi-k3-overlay";
    box.style.cssText = "position:fixed;left:14px;bottom:14px;z-index:2147483647;";
    shadow = box.attachShadow({ mode: "open" });
    (document.body || document.documentElement).appendChild(box);
    shadow.addEventListener("click", () => { collapsed = !collapsed; if (lastR) render(lastR); });
  }

  let lastR = null;
  function render(r) {
    lastR = r;
    if (r.overlay === false) { if (box) { box.remove(); box = null; } return; }
    ensureBox();
    const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
    let body;
    if (r.serverOk === false) {
      body = `<b>Server belum tersambung</b><div class="s">Jalankan <code>python app.py</code> di folder flask_app (${esc(r.server)}).</div>`;
    } else if (r.probability === undefined) {
      body = `<b>Merekam sesi...</b>`;
    } else {
      const yes = r.prediction === 1;
      const p = (r.probability * 100).toFixed(1);
      body = collapsed
        ? `<span class="dot ${yes ? "y" : "n"}"></span><b>${p}%</b>`
        : `<div class="row"><span class="dot ${yes ? "y" : "n"}"></span><b>${yes ? "MEMBELI" : "TIDAK MEMBELI"}</b><span class="p">${p}%</span></div>
           <div class="bar"><i style="width:${Math.min(100, r.probability * 100)}%" class="${yes ? "y" : "n"}"></i><u style="left:${r.threshold * 100}%"></u></div>
           <div class="s">${r.n_pages} halaman &middot; sekarang: ${esc(r.page_label)} (${esc(r.page_category)})</div>
           ${r.converted ? `<div class="s ok">Transaksi terdeteksi</div>` : ""}
           <div class="s">${esc(r.insight)}</div>`;
    }
    shadow.innerHTML = `<style>
      .w{font:13px/1.4 "Segoe UI",system-ui,sans-serif;background:#1d2433;color:#fff;border-radius:12px;
         padding:10px 12px;box-shadow:0 6px 24px rgba(0,0,0,.25);cursor:pointer;max-width:${collapsed ? "none" : "280px"}}
      .t{font-size:10px;letter-spacing:.08em;text-transform:uppercase;color:#9aa4b8;margin-bottom:4px}
      .row{display:flex;align-items:center;gap:6px}.p{margin-left:auto;font-weight:700;font-size:15px}
      .dot{width:9px;height:9px;border-radius:50%;display:inline-block}.y{background:#3ccf7f}.n{background:#ef6a4f}
      .bar{position:relative;height:6px;background:#3a4357;border-radius:3px;margin:7px 0}
      .bar i{position:absolute;left:0;top:0;bottom:0;border-radius:3px}.bar u{position:absolute;top:-3px;width:2px;height:12px;background:#fff}
      .s{color:#c9cfdb;font-size:11.5px;margin-top:3px}.ok{color:#3ccf7f;font-weight:600}
      code{background:#3a4357;padding:0 4px;border-radius:3px}
    </style><div class="w">${collapsed ? "" : `<div class="t">Prediksi intensi pembelian · K3</div>`}${body}</div>`;
  }

  pageview();
})();
