const $ = (id) => document.getElementById(id);
const SITE_LABEL = { shopee: "Shopee", tokopedia: "Tokopedia" };
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
let current = null;

async function checkServer(server) {
  try {
    const r = await fetch(server + "/api/health", { cache: "no-store" });
    return r.ok;
  } catch (e) {
    return false;
  }
}

async function render(st) {
  current = st;
  $("server").value = st.server;
  $("overlay").checked = st.overlay;

  const ok = await checkServer(st.server);
  $("srv-dot").style.background = ok ? "#1b7f4b" : "#b4452f";
  $("srv-text").innerHTML = ok
    ? `Server tersambung: <b>${esc(st.server)}</b>`
    : `Server tidak tersambung. Jalankan <b>python app.py</b> di folder flask_app.`;

  const entries = Object.entries(st.sessions);
  $("sessions").innerHTML = entries.length
    ? entries.map(([site, s]) => {
        const r = s.result;
        const prob = r && r.probability !== undefined
          ? `<span class="p ${r.prediction ? "good" : "bad"}">${(r.probability * 100).toFixed(1)}%</span>`
          : `<span class="muted">menunggu server</span>`;
        return `<div class="card">
          <div class="row"><b>${SITE_LABEL[site] || site}</b>${prob}</div>
          <div class="muted">${s.n_pages} halaman · ${s.returning ? "Returning" : "New"} visitor · mulai
            ${new Date(s.started_at).toLocaleTimeString("id-ID", { hour: "2-digit", minute: "2-digit" })}</div>
          ${r && r.prediction_label ? `<div>${esc(r.prediction_label)}${r.converted ? " · <b>transaksi terdeteksi</b>" : ""}</div>` : ""}
          <div class="actions"><button class="ghost" data-end="${site}">Akhiri sesi &amp; simpan</button></div>
        </div>`;
      }).join("")
    : `<div class="card muted">Belum ada sesi aktif. Buka shopee.co.id atau tokopedia.com untuk mulai merekam.</div>`;

  document.querySelectorAll("[data-end]").forEach((b) => {
    b.onclick = async () => render(await chrome.runtime.sendMessage({ type: "end", site: b.dataset.end }));
  });
}

$("open").onclick = () => chrome.tabs.create({ url: (current ? current.server : "http://127.0.0.1:5000") + "/live" });
$("save").onclick = async () => render(await chrome.runtime.sendMessage({
  type: "settings", server: $("server").value.trim(), overlay: $("overlay").checked,
}));
$("reset").onclick = async () => render(await chrome.runtime.sendMessage({ type: "reset" }));

chrome.runtime.sendMessage({ type: "status" }).then(render);
