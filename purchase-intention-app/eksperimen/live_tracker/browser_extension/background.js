// Service worker ekstensi: menyusun "sesi" ala Google Analytics per situs
// (Shopee / Tokopedia), lalu mengirimnya ke server Flask untuk diprediksi.
//
// Sesi = rangkaian halaman di satu situs; berakhir setelah 30 menit tidak aktif
// atau saat pengguna menekan "Akhiri sesi" di popup.

const DEFAULT_SERVER = "http://127.0.0.1:5000";
const SESSION_TIMEOUT_MS = 30 * 60 * 1000;
const SYNC_EVERY_MS = 10 * 1000;     // kirim ulang durasi tiap 10 detik
const MAX_PAGEVIEWS = 500;

let state = null;
let queue = Promise.resolve();

function siteOf(url) {
  try {
    const h = new URL(url).hostname;
    if (h === "shopee.co.id" || h.endsWith(".shopee.co.id")) return "shopee";
    if (h === "tokopedia.com" || h.endsWith(".tokopedia.com")) return "tokopedia";
  } catch (e) { /* URL tidak valid */ }
  return null;
}

async function load() {
  if (state) return state;
  const saved = (await chrome.storage.local.get("state")).state || {};
  state = Object.assign({
    clientId: crypto.randomUUID(),
    server: DEFAULT_SERVER,
    overlay: true,
    visits: {},       // jumlah sesi per situs -> VisitorType
    sessions: {},     // sesi aktif per situs
    results: {},      // prediksi terakhir per situs
    lastSync: {},
    serverOk: null,
    lastError: "",
  }, saved);
  return state;
}

const save = () => chrome.storage.local.set({ state });

// Semua pesan diproses berurutan supaya data sesi tidak saling menimpa
function serial(fn) {
  const p = queue.then(fn);
  queue = p.catch((e) => console.warn(e));
  return p;
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  serial(() => handle(msg)).then(sendResponse, (e) => sendResponse({ error: String(e) }));
  return true; // jawaban asinkron
});

async function handle(msg) {
  await load();
  switch (msg.type) {
    case "pageview": return onPageview(msg);
    case "tick": return onTick(msg);
    case "cart_click": return onCartClick(msg);
    case "status": return status();
    case "end": await endSession(msg.site); return status();
    case "settings":
      if (typeof msg.server === "string" && msg.server) state.server = msg.server.replace(/\/+$/, "");
      if (typeof msg.overlay === "boolean") state.overlay = msg.overlay;
      await save();
      return status();
    case "reset":
      for (const site of Object.keys(state.sessions)) await endSession(site);
      state.visits = {}; state.results = {};
      await save();
      return status();
    default: return null;
  }
}

function getSession(site, now) {
  let s = state.sessions[site];
  if (s && now - s.last_activity > SESSION_TIMEOUT_MS) {
    endOnServer(s);
    s = null;
  }
  if (!s) {
    const prev = state.visits[site] || 0;
    s = {
      session_id: crypto.randomUUID(),
      client_id: state.clientId,
      site,
      started_at: now,
      last_activity: now,
      returning: prev > 0,
      referrer: "",
      user_agent: navigator.userAgent,
      pageviews: [],
    };
    state.visits[site] = prev + 1;
    state.sessions[site] = s;
    delete state.results[site];
  }
  return s;
}

function addPageview(s, m, now) {
  let pv = s.pageviews.find((p) => p.pv_id === m.pv_id);
  if (!pv) {
    if (!s.pageviews.length) s.referrer = m.referrer || "";
    pv = { pv_id: m.pv_id, url: m.url, title: m.title || "", start: now, active_ms: 0, cart_click: false };
    s.pageviews.push(pv);
    if (s.pageviews.length > MAX_PAGEVIEWS) s.pageviews.splice(0, s.pageviews.length - MAX_PAGEVIEWS);
  }
  return pv;
}

async function onPageview(m) {
  const site = siteOf(m.url);
  if (!site) return null;
  const now = Date.now();
  const s = getSession(site, now);
  addPageview(s, m, now);
  s.last_activity = now;
  await save();
  return sync(site, true);
}

async function onTick(m) {
  const site = siteOf(m.url);
  if (!site) return null;
  const now = Date.now();
  const s = getSession(site, now);           // sesi baru bila sudah lewat 30 menit
  const pv = addPageview(s, m, now);
  pv.active_ms += Math.max(0, Math.min(m.delta || 0, 60000));
  if (m.title) pv.title = m.title;
  s.last_activity = now;
  await save();
  return sync(site, false);
}

async function onCartClick(m) {
  const site = siteOf(m.url);
  if (!site) return null;
  const now = Date.now();
  const s = getSession(site, now);
  addPageview(s, m, now).cart_click = true;
  s.last_activity = now;
  await save();
  return sync(site, true);
}

function payload(s, ended = false) {
  return {
    session_id: s.session_id,
    client_id: s.client_id,
    started_at: s.started_at,
    returning: s.returning,
    referrer: s.referrer,
    user_agent: s.user_agent,
    ended,
    pageviews: s.pageviews.map((p) => ({
      url: p.url, title: p.title, active_ms: p.active_ms, cart_click: p.cart_click,
    })),
  };
}

async function post(path, body) {
  const res = await fetch(state.server + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "HTTP " + res.status);
  return data;
}

function slim(r) {
  return {
    session_id: r.session_id,
    probability: r.probability,
    threshold: r.threshold,
    prediction: r.prediction,
    prediction_label: r.prediction_label,
    converted: r.converted,
    n_pages: r.n_pages,
    page_label: r.current_page ? r.current_page.label : "",
    page_category: r.current_page ? r.current_page.category : "",
    insight: (r.insights || [])[0] || "",
  };
}

async function sync(site, force) {
  const s = state.sessions[site];
  const now = Date.now();
  if (s && (force || now - (state.lastSync[site] || 0) >= SYNC_EVERY_MS)) {
    state.lastSync[site] = now;
    try {
      state.results[site] = slim(await post("/api/live/track", payload(s)));
      state.serverOk = true;
      state.lastError = "";
    } catch (e) {
      state.serverOk = false;
      state.lastError = String(e.message || e);
    }
    await save();
  }
  return { ...(state.results[site] || {}), site, serverOk: state.serverOk,
           error: state.lastError, overlay: state.overlay, server: state.server };
}

function endOnServer(s) {
  post("/api/live/track", payload(s, true)).catch(() => {});
}

async function endSession(site) {
  const s = state.sessions[site];
  if (s) {
    try { await post("/api/live/track", payload(s, true)); } catch (e) { /* server mati */ }
    delete state.sessions[site];
  }
  delete state.results[site];
  await save();
}

function status() {
  const sessions = {};
  for (const [site, s] of Object.entries(state.sessions)) {
    sessions[site] = {
      n_pages: s.pageviews.length,
      started_at: s.started_at,
      returning: s.returning,
      result: state.results[site] || null,
    };
  }
  return { server: state.server, overlay: state.overlay, serverOk: state.serverOk,
           error: state.lastError, visits: state.visits, sessions };
}
