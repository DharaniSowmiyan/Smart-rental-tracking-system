/* Smart Rental Tracking System - frontend
   Stateless backend: the sim clock lives here and rides on ?as_of= */

const API = "http://127.0.0.1:8000";

let META = null, DATE = null, VIEW = "ops", TIMER = null, SPEED = 2000, BUSY = false, PENDING = null;

/* ---------------------------------------------------------------- utils */
const $ = s => document.querySelector(s);

async function get(path) {
  const r = await fetch(API + path);
  if (!r.ok) throw new Error(`${r.status} ${path}`);
  return r.json();
}
async function post(path) {
  const r = await fetch(API + path, { method: "POST" });
  if (!r.ok) throw new Error((await r.json()).detail || r.status);
  return r.json();
}
async function postJson(path, body) {
  const r = await fetch(API + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) {
    const j = await r.json().catch(() => ({}));
    throw new Error(j.detail || r.status);
  }
  return r.json();
}

/* UTC throughout. Parsing "2025-11-01T00:00:00" as LOCAL midnight and then
   calling toISOString() shifts the date back a day in any timezone east of
   Greenwich, so the clock never advances in IST. */
const day = (d, n) => {
  const [y, m, dd] = d.split("-").map(Number);
  return new Date(Date.UTC(y, m - 1, dd + n)).toISOString().slice(0, 10);
};
const nice = d => {
  const [y, m, dd] = d.split("-").map(Number);
  return new Date(Date.UTC(y, m - 1, dd))
    .toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
};
const ms = s => { const [y, m, dd] = s.split("-").map(Number); return Date.UTC(y, m - 1, dd); };

function money(v) {
  if (v == null || isNaN(v)) return "—";
  const n = Math.abs(v);
  if (n >= 1e7) return "₹" + (v / 1e7).toFixed(2) + "Cr";
  if (n >= 1e5) return "₹" + (v / 1e5).toFixed(2) + "L";
  if (n >= 1e3) return "₹" + (v / 1e3).toFixed(1) + "k";
  return "₹" + Math.round(v);
}
const pct = v => v == null || isNaN(v) ? "—" : (v * 100).toFixed(0) + "%";
const num = (v, d = 1) => v == null || isNaN(v) ? "—" : Number(v).toFixed(d);

const TAG = {
  OVERDUE: "t-red", DUE_SOON: "t-amber", IDLE_ON_RENT: "t-cat",
  LONG_UNRENTED: "t-blue", COMBINATION_UNSEEN: "t-red", OUT_OF_RANGE: "t-amber",
  UNASSIGNED_BUT_RUNNING: "t-red", ZERO_USE_RENTAL: "t-cat",
  AVAILABLE: "t-green", OPEN: "t-grey", CLOSED: "t-grey"
};
const tag = r => `<span class="tag ${TAG[r] || "t-grey"}">${(r || "").replace(/_/g, " ")}</span>`;

function table(cols, rows, empty = "Nothing to show") {
  if (!rows || !rows.length) return `<div class="empty">${empty}</div>`;
  const head = cols.map(c => `<th${c.r ? ' style="text-align:right"' : ""}>${c.h}</th>`).join("");
  const body = rows.map(row =>
    "<tr>" + cols.map(c => `<td class="${c.cls || ""}${c.r ? " num" : ""}">${c.f(row)}</td>`).join("") + "</tr>"
  ).join("");
  return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

function card(title, inner, note) {
  return `<section class="card"><h2>${title}${note ? `<span class="note">${note}</span>` : ""}</h2>${inner}</section>`;
}
function kpi(label, value, tone) {
  return `<section class="card kpi ${tone || ""}"><div class="v">${value}</div><div class="l">${label}</div></section>`;
}

/* --------------------------------------------------------------- views */
async function viewOps() {
  const [o, s] = await Promise.all([
    get(`/api/ops?as_of=${DATE}`),
    get(`/api/ops/shortfall?as_of=${DATE}`)
  ]);
  const m = o.summary;

  const strip = `<div class="grid c4">
    ${kpi("Bleeding per day on idle machines", money(m.bleeding_per_day), "red")}
    ${kpi(`Out of position — ${pct(m.overdue_pct_of_fleet)} of ${m.fleet_size} units`, m.overdue_count, "amber")}
    ${kpi("Overrun accrued past promise", money(m.overrun_accrued), "cat")}
    ${kpi(`Unrented ${META.conventions.long_unrented_days}+ days`, `${m.long_unrented_count} · ${money(m.long_unrented_per_day)}/d`, "green")}
  </div>`;

  const queue = card("Action queue", table([
    { h: "Unit", f: r => `<span class="eq">${r.equipment_id}</span>`, },
    { h: "Site", f: r => `<span class="muted">${r.site_id || "—"}</span>` },
    { h: "Reason", f: r => tag(r.reason) },
    { h: "Detail", cls: "small muted", f: r => r.detail },
    { h: "Cost", r: 1, f: r => money(r.cost) },
    { h: "Action", f: r => `<span class="act">${r.action}</span>` }
  ], o.action_queue, "Nothing needs attention today"),
    `${o.action_queue.length} rows · sorted by cost of inaction`);

  const grid = card("Fleet at a glance", table([
    { h: "Type", f: r => r.type },
    { h: "Available", r: 1, f: r => r["Available"] },
    { h: "On rent", r: 1, f: r => r["On rent"] },
    { h: "Due soon", r: 1, f: r => r["Due soon"] },
    { h: "Overdue", r: 1, f: r => `<span style="color:${r["Overdue"] ? "var(--red)" : "inherit"}">${r["Overdue"]}</span>` }
  ], o.fleet_grid), "can I promise one on Thursday?");

  const short = card(`Next ${s.horizon_weeks} weeks — shortfalls only`,
    table([
      { h: "Site", f: r => r.site_id },
      { h: "Type", f: r => r.type },
      { h: "Model", f: r => `<span class="tag t-grey">${r.model}</span>` },
      { h: "Predicted", r: 1, f: r => num(r.predicted_rentals, 2) },
      { h: "Available", r: 1, f: r => num(r.units_available, 2) },
      { h: "Short by", r: 1, f: r => `<b>${num(r.shortfall, 2)}</b>` },
      { h: "Revenue at risk", r: 1, f: r => `<span style="color:var(--red)">${money(r.revenue_at_risk)}</span>` }
    ], s.rows, "Supply covers predicted demand everywhere"),
    `${money(s.total_revenue_at_risk)} at risk · ${num(s.total_predicted, 1)} rentals predicted`);

  return strip + `<div class="grid" style="margin-top:12px">${queue}</div>
    <div class="grid c2" style="margin-top:12px">${short}${grid}</div>`;
}

async function viewAlerts() {
  const [a, ob] = await Promise.all([
    get(`/api/alerts?as_of=${DATE}`),
    get(`/api/alerts/outbox?as_of=${DATE}`),
  ]);

  const pendingTbl = table([
    { h: "Unit", f: r => `<span class="eq">${r.equipment_id}</span>` },
    { h: "Site", f: r => `<span class="muted">${r.site_id || "—"}</span>` },
    { h: "Reason", f: r => tag(r.reason) },
    { h: "Detail", cls: "small muted", f: r => r.detail },
    { h: "To", cls: "small mono", f: r => r.recipient },
    { h: "Channel", f: r => `<span class="tag t-grey">${r.channel}</span>` },
    { h: "", f: r => `<button class="ctl" data-send="${encodeURIComponent(r.alert_key)}">Send</button>` }
  ], a.pending, "No pending alerts — nothing to dispatch");

  const outboxTbl = table([
    { h: "Sent at", cls: "small mono", f: r => r.sent_at },
    { h: "As of", cls: "small mono", f: r => r.as_of },
    { h: "Unit", f: r => `<span class="eq">${r.equipment_id || "—"}</span>` },
    { h: "Reason", f: r => tag(r.reason) },
    { h: "Recipient", cls: "small mono", f: r => r.recipient },
    { h: "Message", cls: "small muted", f: r => r.message }
  ], ob.rows, "Nothing sent yet — use Send on a pending alert");

  const hdr = `<div class="grid c3">
    ${kpi("Pending alerts", a.pending_count, "amber")}
    ${kpi("Sent today", a.sent_today, "green")}
    ${kpi("Outbox total", ob.count, "cat")}
  </div>
  <div style="margin-top:10px;display:flex;gap:8px;flex-wrap:wrap">
    <button class="ctl play" id="send-all"${a.pending_count ? "" : " disabled"}>Send all pending</button>
  </div>`;

  return hdr + `<div class="grid c2" style="margin-top:12px">
    ${card("Pending alerts", pendingTbl, "separate from the ops action queue")}
    ${card("Notification outbox", outboxTbl, "send-and-record trail")}
  </div>
  <div class="card" style="margin-top:12px"><div class="hint" style="margin:0">${a.note}</div></div>`;
}

let UGRP = "type";
async function viewUtil() {
  const u = await get(`/api/utilisation?as_of=${DATE}&by=${UGRP}`);
  const t = u.totals;

  const totals = `<div class="grid c4">
    ${kpi("Rental days in window", Math.round(t.rental_days))}
    ${kpi("Engine hours", Math.round(t.engine_hours))}
    ${kpi("Idle hours — rented, engine off", Math.round(t.idle_hours), "cat")}
    ${kpi("Downtime days — ours, unrented", Math.round(t.downtime_days), "amber")}
  </div>
  <div class="grid c2" style="margin-top:12px">
    ${kpi("Occupancy — machine-days rented ÷ owned", pct(t.occupancy), "green")}
    ${kpi("Engine utilisation — engine ÷ (engine + idle)", pct(t.engine_utilisation), "green")}
  </div>
  <div class="hint">Idle is the customer's waste and we still bill it — that is a conversation about right-sizing.
  Downtime is ours and nobody is paying for it — that is a redeployment or a purchasing decision.
  Same low number, opposite actions.</div>`;

  const key = UGRP === "site" ? "site_id" : UGRP === "type" ? "type" : "equipment_id";
  const cols = [
    { h: UGRP === "machine" ? "Unit" : UGRP, f: r => UGRP === "machine" ? `<span class="eq">${r[key]}</span>` : r[key] },
    { h: "Rentals", r: 1, f: r => r.rentals },
    { h: "Utilisation", r: 1, f: r => pct(r.utilisation) },
    { h: "Idle hrs", r: 1, f: r => Math.round(r.idle_hours) },
    { h: "Idle cost", r: 1, f: r => money(r.idle_cost) },
    { h: "Fuel/eng-hr", r: 1, f: r => num(r.fuel_per_engine_hour, 2) },
    { h: "Avg days over", r: 1, f: r => num(r.avg_days_over, 1) },
    { h: "% late", r: 1, f: r => pct(r.pct_late) },
    { h: "Overrun", r: 1, f: r => money(r.overrun_cost) }
  ];
  if (UGRP === "machine") cols.splice(1, 0, { h: "Type", f: r => `<span class="muted">${r.type}</span>` });

  const seg = `<div class="seg" style="margin-bottom:10px">
    ${["site", "type", "machine"].map(g => `<button data-grp="${g}" class="${g === UGRP ? "on" : ""}">${g}</button>`).join("")}
  </div>`;

  const tbl = card("Grouped analysis", seg + table(cols, u.rows), "worst utilisation first");

  return totals + `<div class="grid" style="margin-top:12px">${tbl}
    ${card("Idle share over time", spark(u.idle_trend), "direction matters more than level")}</div>`;
}

function spark(rows) {
  if (!rows || rows.length < 2) return `<div class="empty">Not enough history</div>`;
  const v = rows.map(r => r.idle_share).filter(x => x != null);
  if (v.length < 2) return `<div class="empty">Not enough history</div>`;
  const lo = Math.min(...v), hi = Math.max(...v), rng = (hi - lo) || 1;
  const W = 900, H = 120;
  const pts = v.map((y, i) => `${(i / (v.length - 1)) * W},${H - ((y - lo) / rng) * (H - 16) - 8}`).join(" ");
  return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:120px">
    <polyline points="${pts}" fill="none" stroke="var(--cat)" stroke-width="2"/>
  </svg>
  <div class="small muted mono" style="display:flex;justify-content:space-between;margin-top:6px">
    <span>${pct(v[0])}</span><span>${v.length} weeks</span><span>${pct(v[v.length - 1])}</span></div>`;
}

async function viewRentals() {
  const [r, avail] = await Promise.all([
    get(`/api/rentals/live?as_of=${DATE}`),
    get(`/api/equipment/available?as_of=${DATE}`),
  ]);

  const siteOpts = avail.sites.map(s =>
    `<option value="${s.site_id}">${s.site_id} — ${s.site_name}</option>`).join("");
  const unitOpts = avail.rows.map(x =>
    `<option value="${x.equipment_id}">${x.equipment_id} (${x.type})</option>`).join("");
  const defaultReturn = day(DATE, 14);

  const checkin = card("Issue machine to site (check-in)", `
    <div class="hint" style="margin:0 0 10px">${avail.naming_note}</div>
    <div class="form-row">
      <label>Unit<select class="ctl" id="ci-unit"><option value="">—</option>${unitOpts}</select></label>
      <label>Site<select class="ctl" id="ci-site"><option value="">—</option>${siteOpts}</select></label>
      <label>Promised return<input class="ctl" id="ci-return" type="date" value="${defaultReturn}"></label>
      <button class="ctl play" id="ci-go">Issue to site</button>
    </div>
    <div id="ci-out"></div>`, `${avail.rows.length} units available in yard`);

  const tbl = table([
    { h: "Unit", f: x => `<span class="eq">${x.equipment_id}</span>` },
    { h: "Type", f: x => `<span class="muted">${x.type}</span>` },
    { h: "Site", f: x => x.site_id || `<span class="muted">unassigned</span>` },
    { h: "Out since", f: x => `<span class="small muted">${x.check_in_date}</span>` },
    { h: "Promised", f: x => `<span class="small muted">${x.expected_return_date}</span>` },
    { h: "Status", f: x => tag(x.status) },
    { h: "Days out", r: 1, f: x => Math.round(x.days_out) },
    { h: "Util", r: 1, f: x => pct(x.utilisation) },
    { h: "Billed", r: 1, f: x => money(x.billed) },
    { h: "", f: x => `<button class="ctl" data-return="${x.rental_id}" title="Record return to yard (check_out_date)">Return</button>` }
  ], r.rows, "Nothing on rent");

  const scan = card("Scan or enter unit", `
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
      <input class="ctl" id="qr" placeholder="EQX1001" style="width:150px;font-family:var(--mono)">
      <button class="ctl play" id="look">Look up</button>
      <span class="hint" style="margin:0">QR encodes the equipment id and nothing else — the brief permits simulated scanning.</span>
    </div><div id="qrout"></div>`);

  return `<div class="grid">${checkin}${scan}${card(`Live rentals — ${r.count} units out`, tbl,
    "check_in_date = dispatch day · Return closes the rental at the current sim date")}</div>`;
}

async function viewAnom() {
  const [a, sc] = await Promise.all([
    get(`/api/anomalies?as_of=${DATE}`),
    get(`/api/anomalies/scorecard`)
  ]);

  const rules = card("Layer 1 — hard rules", table([
    { h: "Unit", f: r => `<span class="eq">${r.equipment_id}</span>` },
    { h: "Rule", f: r => tag(r.reason) },
    { h: "Detail", cls: "small muted", f: r => r.detail },
    { h: "Days", r: 1, f: r => r.days },
    { h: "Action", f: r => `<span class="act">${r.action}</span>` }
  ], a.rules, "No rule violations in the window"),
    "logical facts — no history needed");

  const stat = card("Layer 2 — learned normal", table([
    { h: "Unit", f: r => `<span class="eq">${r.equipment_id}</span>` },
    { h: "Layer", f: r => `<span class="tag ${r.layer === "JOINT" ? "t-red" : "t-amber"}">${r.layer}</span>` },
    { h: "Days", r: 1, f: r => r.days },
    { h: "Driver", f: r => `<b class="mono small">${r.driver || "—"}</b>` },
    { h: "Distance", r: 1, f: r => r.distance == null ? "—" : `${num(r.distance, 2)} / ${num(r.threshold, 2)}` },
    { h: "Fields against that unit's own normal", cls: "small muted mono", f: r => r.detail }
  ], a.statistical, "Nothing outside normal"),
    `${a.lookback_days}-day window · sustained ${a.sustain_days}+ days`);

  const layers = card("Precision and recall", table([
    { h: "Layer", f: r => r.layer },
    { h: "True pos", r: 1, f: r => r.true_positives },
    { h: "False pos", r: 1, f: r => r.false_positives },
    { h: "Missed", r: 1, f: r => r.false_negatives },
    { h: "Precision", r: 1, f: r => num(r.precision, 3) },
    { h: "Recall", r: 1, f: r => num(r.recall, 3) },
    { h: "F1", r: 1, f: r => `<b>${num(r.f1, 3)}</b>` }
  ], sc.layers), `out of sample · ${sc.evaluated_on}`);

  const byt = card("By anomaly type", table([
    { h: "Type", f: r => tag(r.anomaly_type) },
    { h: "Planted", r: 1, f: r => r.n },
    { h: "Caught by bands", r: 1, f: r => `<span style="color:${r.caught_by_bands ? "inherit" : "var(--red)"}">${r.caught_by_bands}</span>` },
    { h: "Caught jointly", r: 1, f: r => `<span style="color:var(--green)">${r.caught_by_joint}</span>` },
    { h: "Either", r: 1, f: r => r.caught_by_either }
  ], sc.by_type), "compound cases sit inside every single-field band");

  return `<div class="grid">${rules}${stat}</div>
    <div class="grid c2" style="margin-top:12px">${layers}${byt}</div>
    <div class="card" style="margin-top:12px"><div class="hint" style="margin:0">${sc.note}<br>
    Anomalies are planted in the generator with a hidden label, so these are measured against a known
    answer key rather than asserted. The alternative — reporting "the model flagged 5%" — is only ever
    true because someone set the contamination rate by hand.</div></div>`;
}

async function viewFc() {
  const f = await get(`/api/forecast?as_of=${DATE}`);
  const byGrain = g => f.model_comparison.filter(r => r.grain === g);

  const cmp = g => table([
    { h: "Model", f: r => r.model === "pooled_gbm" ? `<b>${r.model}</b>` : r.model },
    { h: "MAE", r: 1, f: r => num(r.mae, 3) },
    { h: "MASE", r: 1, f: r => `<span style="color:${r.mase < 1 ? "var(--green)" : "var(--red)"}">${num(r.mase, 3)}</span>` }
  ], byGrain(g));

  const win = card("Winner per series", table([
    { h: "Series", f: r => r.key },
    { h: "Model", f: r => `<span class="tag t-cat">${r.model}</span>` },
    { h: "MAE", r: 1, f: r => num(r.mae, 3) },
    { h: "MASE", r: 1, f: r => num(r.mase, 3) }
  ], f.winners), "chosen by measured error, not intuition");

  const rows = card("Predicted demand, next two weeks", table([
    { h: "Site", f: r => r.site_id },
    { h: "Type", f: r => r.type },
    { h: "Predicted", r: 1, f: r => num(r.predicted_rentals, 2) },
    { h: "Available", r: 1, f: r => num(r.units_available, 2) },
    { h: "Short by", r: 1, f: r => r.shortfall > 0 ? `<b style="color:var(--red)">${num(r.shortfall, 2)}</b>` : "—" },
    { h: "Expected revenue", r: 1, f: r => money(r.expected_revenue) },
    { h: "At risk", r: 1, f: r => r.revenue_at_risk > 0 ? `<span style="color:var(--red)">${money(r.revenue_at_risk)}</span>` : "—" }
  ], f.rows));

  return `<div class="grid c3">
      ${kpi("Rentals predicted", num(f.total_predicted, 1), "cat")}
      ${kpi("Expected revenue", money(f.total_expected_revenue), "green")}
      ${kpi("Revenue at risk", money(f.total_revenue_at_risk), "red")}
    </div>
    <div class="grid c2" style="margin-top:12px">
      ${card("Type level — hierarchical", cmp("type"), "primary path")}
      ${card("Site × type — direct", cmp("site_x_type"), "comparison")}
    </div>
    <div class="grid c2" style="margin-top:12px">${rows}${win}</div>
    <div class="card" style="margin-top:12px"><div class="hint" style="margin:0">
      ${f.metric_note}.<br>${f.backtest_note}. MASE below 1 means the model beat a naive forecast.<br>
      Site × type series are 66% zeros; the four type-level series are 2–15% zeros, so the primary path
      forecasts by type and splits across sites by historical share.</div></div>`;
}

async function viewRedep() {
  const r = await get(`/api/redeploy?as_of=${DATE}`);
  const tbl = table([
    { h: "Unit", f: x => `<span class="eq">${x.equipment_id}</span>` },
    { h: "Type", f: x => `<span class="muted">${x.type}</span>` },
    { h: "Source", f: x => `<span class="tag ${x.source === "yard" ? "t-green" : "t-amber"}">${x.source}</span>` },
    { h: "From", f: x => x.from_site || "yard" },
    { h: "To", f: x => `<b>${x.to_site}</b>` },
    { h: "Why it is free", cls: "small muted", f: x => x.reason },
    { h: "Short by", r: 1, f: x => num(x.shortfall_at_destination, 2) },
    { h: "Recovers", r: 1, f: x => `<span style="color:var(--green)">${money(x.est_revenue_recovered)}</span>` },
    { h: "Action", f: x => `<span class="act">${x.action}</span>` }
  ], r.rows, "No transfer is worth making today");

  return `<div class="grid c2">
      ${kpi("Recoverable by moving units", money(r.total_recoverable), "green")}
      ${kpi("Transfers recommended", r.rows.length, "cat")}
    </div>
    <div class="grid" style="margin-top:12px">${card("Redeploy recommendations", tbl, r.assumption)}</div>
    <div class="card" style="margin-top:12px"><div class="hint" style="margin:0">
      This is the loop closing: log usage → detect under-use → forecast where it is needed →
      prescribe the move, with a figure attached. The yard is preferred because it needs no
      customer conversation; in peak season the yard is empty and every candidate is a recall.</div></div>`;
}

/* --------------------------------------------------------------- render */
const VIEWS = { ops: viewOps, alerts: viewAlerts, util: viewUtil, rentals: viewRentals, anom: viewAnom, fc: viewFc, redep: viewRedep };

async function render() {
  if (BUSY) return;
  BUSY = true;
  try {
    $("#main").innerHTML = await VIEWS[VIEW]();
    wire();
  } catch (e) {
    $("#main").innerHTML = `<div class="err"><b>Cannot reach the API.</b><br>
      ${e.message}<br><br>Start it with <span class="mono">uvicorn backend.main:app --port 8000</span>
      and reload.</div>`;
  }
  BUSY = false;
  if (PENDING) { PENDING = null; render(); }
}

function wire() {
  document.querySelectorAll("[data-grp]").forEach(b =>
    b.onclick = () => { UGRP = b.dataset.grp; render(); });
  document.querySelectorAll("[data-return]").forEach(b =>
    b.onclick = async () => {
      b.disabled = true; b.textContent = "…";
      try { await post(`/api/rentals/${b.dataset.return}/checkout?as_of=${DATE}`); render(); }
      catch (e) { b.textContent = "failed"; alert(e.message); }
    });
  document.querySelectorAll("[data-send]").forEach(b =>
    b.onclick = async () => {
      b.disabled = true; b.textContent = "…";
      try {
        const key = decodeURIComponent(b.dataset.send);
        await post(`/api/alerts/send?as_of=${DATE}&alert_key=${encodeURIComponent(key)}`);
        render();
      } catch (e) { b.textContent = "failed"; alert(e.message); }
    });
  const sendAll = $("#send-all");
  if (sendAll) sendAll.onclick = async () => {
    sendAll.disabled = true; sendAll.textContent = "Sending…";
    try { await post(`/api/alerts/send-all?as_of=${DATE}`); render(); }
    catch (e) { sendAll.textContent = "failed"; alert(e.message); }
  };
  const ciGo = $("#ci-go");
  if (ciGo) ciGo.onclick = async () => {
    const equipment_id = ($("#ci-unit").value || "").trim();
    const site_id = ($("#ci-site").value || "").trim();
    const expected_return_date = $("#ci-return").value;
    if (!equipment_id || !site_id || !expected_return_date) {
      $("#ci-out").innerHTML = `<div class="err" style="margin-top:10px">Pick unit, site, and return date.</div>`;
      return;
    }
    ciGo.disabled = true; ciGo.textContent = "…";
    try {
      const res = await postJson(`/api/rentals/checkin?as_of=${DATE}`, {
        equipment_id, site_id, expected_return_date,
      });
      $("#ci-out").innerHTML = `<div style="margin-top:10px;padding:10px;background:var(--panel2);border-radius:6px">
        <span class="eq">${res.equipment_id}</span> issued to <b>${res.site_id}</b>
        · rental #${res.rental_id} · promised ${res.expected_return_date}</div>`;
      render();
    } catch (e) {
      ciGo.textContent = "Issue to site"; ciGo.disabled = false;
      $("#ci-out").innerHTML = `<div class="err" style="margin-top:10px">${e.message}</div>`;
    }
  };
  const look = $("#look");
  if (look) look.onclick = async () => {
    const id = ($("#qr").value || "").trim().toUpperCase();
    if (!id) return;
    try {
      const m = await get(`/api/machine/${id}?as_of=${DATE}`);
      const x = m.machine;
      $("#qrout").innerHTML = `<div style="margin-top:12px;padding:12px;background:var(--panel2);border-radius:6px">
        <span class="eq" style="font-size:16px">${x.equipment_id}</span>
        <span class="muted"> ${x.type} · ${money(x.rate_per_day)}/day</span> ${tag(x.status)}
        <div class="small muted" style="margin-top:6px">
          ${x.site_id ? "at " + x.site_id : "in the yard"} ·
          ${m.rentals.length} rentals on record · last 30 days: ${m.recent_usage.length} usage rows</div></div>`;
    } catch (e) { $("#qrout").innerHTML = `<div class="err" style="margin-top:12px">${id} not found</div>`; }
  };
}

function setDate(d) {
  if (!META) return;
  if (d < META.replay_start) d = META.replay_start;
  if (d > META.sim_end) { d = META.sim_end; stop(); }
  DATE = d;
  $("#date").textContent = nice(d);
  const a = ms(META.replay_start), b = ms(META.sim_end), c = ms(d);
  $("#prog").style.width = ((c - a) / (b - a) * 100) + "%";
  if (BUSY) { PENDING = d; return; }   // a newer date supersedes the render in flight
  render();
}
function stop() { clearInterval(TIMER); TIMER = null; $("#play").textContent = "Play"; }
function play() {
  if (TIMER) return stop();
  $("#play").textContent = "Pause";
  TIMER = setInterval(() => setDate(day(DATE, 1)), SPEED);
}

/* ----------------------------------------------------------------- boot */
(async function boot() {
  try {
    META = await get("/api/meta");
  } catch (e) {
    $("#main").innerHTML = `<div class="err"><b>Cannot reach the API at ${API}.</b><br>
      Run <span class="mono">uvicorn backend.main:app --port 8000</span> from the project root, then reload.</div>`;
    $("#sub").textContent = "offline";
    return;
  }
  $("#sub").textContent =
    `${META.fleet_size} units · ${META.sites.length} sites · history to ${META.history_end} · replay ${META.replay_start} → ${META.sim_end}`;

  document.querySelectorAll("[data-view]").forEach(b => b.onclick = () => {
    document.querySelectorAll("[data-view]").forEach(x => x.classList.remove("on"));
    b.classList.add("on"); VIEW = b.dataset.view; render();
  });
  $("#back").onclick = () => { stop(); setDate(day(DATE, -1)); };
  $("#fwd").onclick = () => { stop(); setDate(day(DATE, 1)); };
  $("#play").onclick = play;
  $("#speed").onchange = e => { SPEED = +e.target.value; if (TIMER) { stop(); play(); } };
  $("#speed").value = "2000";

  setDate(META.replay_start);
})();