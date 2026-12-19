"use strict";
// All text from the server, the model or a news item is inserted as text nodes, never as HTML.

const SETUPS = { VCP: "Volatility contraction", HTF: "High tight flag", EP: "Episodic pivot", CB: "Consolidation breakout", MB: "Momentum burst" };
const PLAYBOOKS = { minervini: "Minervini playbook", qullamaggie: "Qullamaggie playbook", bonde: "Bonde playbook" };
const SOURCES = { deterministic_core: "Chart facts", pattern_memory: "Historical edge", search_news: "Company news", get_filing: "Company filing", get_earnings_calendar: "Event calendar", get_quote: "Latest price" };
const VERDICTS = {
  keep: ["✓", "Keep", "The evidence supports the trade at its full planned size."],
  downgrade: ["▼", "Downgrade", "There is a real concern, so the position is cut in half."],
  veto: ["✕", "Veto", "Do not trade. Nothing is sent for approval."],
};
const STATUS = { awaiting_approval: "Waiting for your decision", approved: "Approved, order not yet recorded", filled: "Order recorded", rejected: "Rejected by you", vetoed: "No action needed", stale: "Price or limits changed, analyse again", expired: "Approval window closed, analyse again", blocked: "Blocked by a safety check", undelivered: "Briefing not delivered" };
const STEPS = [["scanner", "Screen chart", "Code"], ["backtest", "Check history", "Code"], ["risk", "Size trade", "Code"], ["ground", "News and filings", "Code"], ["specialist", "Specialist", "AI"], ["challenger", "Challenger", "AI"], ["arbitrator", "Arbitrator", "AI"], ["audit", "Verify quotes", "Code"]];
const PAGES = [["analyse", "Analyse"], ["results", "Results"], ["decide", "Decide"], ["track", "Track"], ["messaging", "Messaging"], ["guide", "How it works"]];
const STARTERS = ["ARVN", "CYGN", "FLUX", "HELX", "KITE"];
const RETRY = ["stale", "expired", "blocked", "undelivered"];

let S = null, drawn = "", lastPoll = 0, sending = false;
const ui = { picked: new Set(STARTERS), reasoner: null, asking: null, selected: null, message: null, drafts: {}, charts: {} };

// --- Helpers --------------------------------------------------------------------------------------
function make(ns, tag, attrs, kids) {
  const [name, ...classes] = tag.split(".");
  const el = ns ? document.createElementNS(ns, name) : document.createElement(name);
  if (classes.length) el.setAttribute("class", classes.join(" "));
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") el.style.cssText = v; // allowed by the CSP, unlike the attribute
    else if (k === "value") el.value = v;
    else if (k === "checked") el.checked = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...kids.flat(9).filter(x => x !== null && x !== undefined && x !== false));
  return el;
}
const h = (tag, attrs, ...kids) => attrs && (typeof attrs !== "object" || attrs instanceof Node || Array.isArray(attrs)) ? make(null, tag, {}, [attrs, ...kids]) : make(null, tag, attrs, kids);
const s = (tag, attrs, ...kids) => make("http://www.w3.org/2000/svg", tag, attrs, kids);
const money = (x, d = 0) => (x < 0 ? "-$" : "$") + Math.abs(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
const signed = (x, d = 1) => (x >= 0 ? "+" : "") + pct(x, d);
const day = iso => new Date(iso.slice(0, 10) + "T12:00:00").toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
const clock = sec => `${Math.floor(sec / 60)}:${String(Math.floor(sec % 60)).padStart(2, "0")}`;
const sentence = t => t ? t.charAt(0).toUpperCase() + t.slice(1) : "";
const $ = id => document.getElementById(id);

function toast(text, bad) {
  const t = $("toast");
  t.textContent = text; t.className = "show" + (bad ? " bad" : "");
  clearTimeout(toast.timer); toast.timer = setTimeout(() => { t.className = ""; }, bad ? 7000 : 4000);
}
async function post(path, body = {}, success) {
  if (sending) return false;
  sending = true;
  try {
    const r = await fetch("/api/" + path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const data = await r.json();
    if (!r.ok) { toast(sentence(data.error), true); return false; }
    if (success) toast(typeof success === "function" ? success(data.result) : success);
    return data.result ?? true;
  } catch { toast("Nexus is not responding. Is it still running in your terminal?", true); return false; }
  finally { sending = false; await poll(); }
}
const draft = (key, fallback = "") => ui.drafts[key] ?? fallback;
const input = (tag, key, attrs, fallback) => h(tag, { id: key, ...attrs, value: draft(key, fallback), oninput: e => { ui.drafts[key] = e.target.value; } });
const verdict = (v, big) => v ? h(`span.verdict.${v}${big ? ".lg" : ""}`, h("span", { "aria-hidden": "true" }, VERDICTS[v][0]), VERDICTS[v][1]) : h("span.verdict.none", "Screened out");
const head = (title, text, extra) => h("div.head", h("div", h("h1", title), h("p", text)), extra);
const tile = (label, value, note) => h("div.tile", h("span", label), h("b", value), note && h("small", note));
const latest = () => { const by = {}; for (const x of S.signals) by[x.ticker] = x; return by; };
const pending = () => S.signals.filter(x => x.status === "awaiting_approval");
const go = page => { location.hash = page; };

// --- Charts ---------------------------------------------------------------------------------------
function spark(values) {
  const lo = Math.min(...values), hi = Math.max(...values), W = 140, H = 34;
  const d = values.map((v, i) => `${i ? "L" : "M"}${(i / (values.length - 1) * W).toFixed(1)} ${(H - 3 - (v - lo) / (hi - lo || 1) * (H - 6)).toFixed(1)}`).join("");
  return s("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", "aria-hidden": "true" },
    s("path", { d, fill: "none", stroke: "var(--series)", "stroke-width": 1.6, "vector-effect": "non-scaling-stroke", "stroke-linejoin": "round" }));
}
function priceChart(bars, plan) {
  const W = 860, H = 280, L = 46, R = 96, T = 12, B = 26;
  const refs = plan ? [["Entry", plan.entry], ["Stop", plan.stop]] : [];
  const all = [...bars.map(b => b.close), ...refs.map(r => r[1])];
  const lo0 = Math.min(...all), hi0 = Math.max(...all), raw = (hi0 - lo0) / 4 || 1, mag = 10 ** Math.floor(Math.log10(raw));
  const unit = [1, 2, 5, 10].map(m => m * mag).find(m => m >= raw), lo = Math.floor(lo0 / unit) * unit, hi = Math.ceil(hi0 / unit) * unit;
  const x = i => L + i / (bars.length - 1) * (W - L - R), y = v => T + (hi - v) / (hi - lo) * (H - T - B);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Closing price over ${bars.length} sessions` + refs.map(r => `, ${r[0].toLowerCase()} ${r[1].toFixed(2)}`).join("") });
  for (let v = lo; v <= hi + unit / 2; v += unit) svg.append(s("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "#e4e9ee" }), s("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(unit < 1 ? 1 : 0)));
  for (const i of [0, Math.floor(bars.length / 3), Math.floor(bars.length * 2 / 3), bars.length - 1])
    svg.append(s("text", { x: x(i), y: H - 6, "text-anchor": i ? i === bars.length - 1 ? "end" : "middle" : "start" }, new Date(bars[i].date.slice(0, 10) + "T12:00").toLocaleDateString("en-US", { month: "short", day: "numeric" })));
  let above = -99;
  for (const [name, v] of refs) {
    const ly = Math.max(y(v), above + 16); above = ly;
    svg.append(s("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "#51606f", "stroke-width": 1.5, "stroke-dasharray": "6 4" }), s("text.ref", { x: W - R + 8, y: ly + 4 }, `${name} ${v.toFixed(2)}`));
  }
  const d = bars.map((b, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(b.close).toFixed(1)}`).join(""), n = bars.length - 1;
  const hair = s("line", { y1: T, y2: H - B, stroke: "#8795a3", visibility: "hidden" }), dot = s("circle", { r: 4.5, cx: x(n), cy: y(bars[n].close), fill: "var(--series)", stroke: "#fff", "stroke-width": 2 });
  svg.append(hair, s("path", { d, fill: "none", stroke: "var(--series)", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }), dot);
  const tip = h("div.tip", { hidden: true }), box = h("div.chart", { tabindex: 0, "aria-label": "Price chart. Use the arrow keys to read each session." }, svg, tip);
  let at = n;
  const show = i => {
    at = Math.max(0, Math.min(n, i));
    hair.setAttribute("x1", x(at)); hair.setAttribute("x2", x(at)); hair.setAttribute("visibility", "visible");
    dot.setAttribute("cx", x(at)); dot.setAttribute("cy", y(bars[at].close));
    tip.replaceChildren(h("b", bars[at].close.toFixed(2)), day(bars[at].date)); tip.hidden = false;
    const share = x(at) / W; tip.style.left = share * 100 + "%"; tip.style.transform = `translateX(${share > .6 ? "calc(-100% - 10px)" : "10px"})`;
  };
  const hide = () => { tip.hidden = true; hair.setAttribute("visibility", "hidden"); dot.setAttribute("cx", x(n)); dot.setAttribute("cy", y(bars[n].close)); };
  box.addEventListener("pointermove", e => { const r = svg.getBoundingClientRect(); show(Math.round(((e.clientX - r.left) / r.width * W - L) / (W - L - R) * n)); });
  box.addEventListener("pointerleave", hide); box.addEventListener("blur", hide); box.addEventListener("focus", () => show(n));
  box.addEventListener("keydown", e => { const m = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (m) { e.preventDefault(); show(at + m); } });
  return h("div", box, h("details", h("summary", "Show the last 10 closes as a table"), h("table", h("thead", h("tr", h("th", "Date"), h("th.r", "Close"))), h("tbody", bars.slice(-10).reverse().map(b => h("tr", h("td", day(b.date)), h("td.r", b.close.toFixed(2))))))));
}
async function loadChart(x, slot) {
  const key = x.ticker + S.as_of + S.session;
  if (!ui.charts[key]) {
    try { const r = await fetch("/api/chart/" + encodeURIComponent(x.ticker)); ui.charts[key] = (await r.json()).result; } catch { /* handled below */ }
  }
  slot.replaceChildren(ui.charts[key] ? priceChart(ui.charts[key], x.plan || x.trace.base_plan) : h("p.muted", "The price history could not be loaded."));
}

// --- Analyse --------------------------------------------------------------------------------------
function reasonerOptions() {
  const has = m => S.models.includes(m);
  return [
    { id: "nemotron-3-nano:4b", reasoner: "nemotron", name: "Nemotron 4B", note: "AI on this laptop. Quicker and simpler, about 2 to 3 minutes per stock.", off: !has("nemotron-3-nano:4b") },
    { id: "nemotron-3-nano:30b", reasoner: "nemotron", name: "Nemotron 30B", note: "AI on this laptop. Debates more thoroughly, about 3 to 5 minutes per stock.", off: !has("nemotron-3-nano:30b") },
    { id: "offline", reasoner: "offline", name: "Instant rules (no AI)", note: "Matches fixed phrases. Use it to show the screens in seconds.", off: false },
  ];
}
function analyse() {
  if (S.job?.kind === "analysis") return [head("Analysis in progress", "Each stock passes through the same eight steps. Finished stocks appear under Results straight away."), h("div", { id: "progress" })];
  const by = latest(), options = reasonerOptions();
  if (!options.some(o => o.id === ui.reasoner && !o.off)) ui.reasoner = options.find(o => !o.off).id;
  const done = u => u.screened_out || (by[u.ticker] && !RETRY.includes(by[u.ticker].status) && !by[u.ticker].fallback);
  const free = S.universe.filter(u => !done(u)).map(u => u.ticker), chosen = free.filter(t => ui.picked.has(t));
  const pick = set => { ui.picked = new Set(set); draw(true); };
  return [
    head("Which stocks should Nexus analyse?", "Choose the stocks and the model that will read the evidence. Nexus checks the chart, history, risk, news and filings, then brings you a recommendation to approve or reject."),
    !S.can_analyse && h("div.notice.info", { style: "margin-bottom:18px" }, "You have moved past the analysis date. Start a new session to analyse again. ", h("button.link", { onclick: reset }, "Start a new session")),
    h("div.two",
      h("section.card", h("div.row.between", h("h2", "Stocks"), h("div", h("button.link", { onclick: () => pick(free) }, "Select all"), h("button.link", { onclick: () => pick(STARTERS) }, "Suggested five"), h("button.link", { onclick: () => pick([]) }, "Clear"))),
        h("div.stocks", S.universe.map(u => {
          const x = by[u.ticker], off = done(u), on = !off && ui.picked.has(u.ticker);
          return h("button.stock", { "aria-pressed": String(on), disabled: off || !S.can_analyse, onclick: () => { on ? ui.picked.delete(u.ticker) : ui.picked.add(u.ticker); draw(true); } },
            h("b", u.ticker), h("span.small.muted", u.sector), on && h("span.tick", { "aria-hidden": "true" }, "✓"),
            off ? h("span", { style: "margin-top:8px" }, verdict(x?.verdict)) : spark(u.closes));
        })),
        h("p.small.muted", { style: "margin-top:14px" }, "These are invented companies with invented prices, news and filings. Lines show the last 60 closes.")),
      h("section.card", h("h2", "Who reads the evidence?"),
        h("div.reasoners", options.map(o => h("label.reasoner", h("input", { type: "radio", name: "reasoner", checked: ui.reasoner === o.id, disabled: o.off, onchange: () => { ui.reasoner = o.id; draw(true); } }),
          h("span", h("b", o.name), h("span.small.muted", o.off ? "Not available. Open Ollama and install this model." : o.note))))),
        h("button.btn.primary.big", { style: "width:100%", disabled: !chosen.length || !S.can_analyse || !!S.job || S.kill?.on, onclick: () => { const o = options.find(o => o.id === ui.reasoner); post("run", { tickers: chosen, reasoner: o.reasoner, model: o.reasoner === "nemotron" ? o.id : null }); } },
          chosen.length ? `Analyse ${chosen.length} ${chosen.length === 1 ? "stock" : "stocks"}` : "Choose a stock"),
        S.kill?.on && h("p.small", { style: "margin-top:10px" }, "The kill switch is on. Release it in the sidebar first."),
        h("p.small.muted", { style: "margin-top:14px" }, "Nexus only advises. It cannot place an order.")))];
}
function drawProgress() {
  const box = $("progress"), j = S.job;
  if (!box || j?.kind !== "analysis") return;
  const seen = new Set(j.stages), at = j.stage === "rebuttal" ? "challenger" : j.stage;
  const idx = STEPS.findIndex(x => x[0] === at);
  box.replaceChildren(h("section.card",
    h("div.row.between", h("div", h("h2", j.ticker ? `Analysing ${j.ticker}` : "Getting ready"), h("p.muted", `Stock ${Math.min(j.done.length + 1, j.tickers.length)} of ${j.tickers.length}, with ${j.reasoner === "offline" ? "instant rules" : j.model}`)),
      h("div.row", h("span.num", { style: "font-size:22px;font-weight:600" }, clock(S.now - (j.ticker_started || j.started))), h("button.btn", { disabled: !!j.stopping, onclick: () => post("stop", {}, "Nexus will stop after this stock.") }, j.stopping ? "Stopping after this stock" : "Stop after this stock"))),
    h("div.steps", STEPS.map(([id, name, who], i) => h("div.step" + (i === idx ? ".now" : i < idx || (idx < 0 && seen.has(id)) ? ".done" : ""), name, h("small", j.stage === "rebuttal" && i === idx ? "AI, Specialist replying" : who)))),
    h("h3", { style: "margin:24px 0 10px" }, "Queue"),
    h("div.chips", j.tickers.map(t => h("span.chip.row" + (t === j.ticker && !j.done.includes(t) ? ".on" : ""), t, j.done.includes(t) && verdict(latest()[t]?.verdict)))),
    j.reasoner === "nemotron" && h("p.small.muted", { style: "margin-top:20px" }, "The AI steps take the longest. Keep the laptop awake; approval windows do not start running until the analysis ends.")));
}

// --- Results --------------------------------------------------------------------------------------
const cite = c => h("blockquote", h("span.eid", c.evidence_id), `“${c.quote}”`);
function marked(item, quotes) {
  let parts = [item.text];
  for (const q of quotes) parts = parts.flatMap(p => { if (typeof p !== "string") return [p]; const i = p.indexOf(q); return i < 0 ? [p] : [p.slice(0, i), h("mark", q), p.slice(i + q.length)]; });
  return h("p", parts);
}
function results() {
  const signals = S.signals, out = S.universe.filter(u => u.screened_out);
  if (!signals.length && !out.length) return [head("Results", "The reasoning behind every recommendation."), h("div.card.empty", h("h2", "No results yet"), h("p", "Run an analysis to see a verdict, the agents' debate and the evidence behind it."), h("button.btn.primary", { onclick: () => go("analyse") }, "Choose stocks"))];
  const picked = signals.find(x => x.id === ui.selected) || out.find(u => u.ticker === ui.selected) || signals[0] || out[0];
  const list = [...signals.map(x => h("button.pick", { "aria-current": picked === x ? "true" : null, onclick: () => { ui.selected = x.id; draw(true); } }, h("span.row.between", h("b", x.ticker), verdict(x.verdict)), h("span.small.muted", x.id.includes("-R") ? "Second look" : SETUPS[x.setup] || "Not classified"))),
    ...out.map(u => h("button.pick", { "aria-current": picked === u ? "true" : null, onclick: () => { ui.selected = u.ticker; draw(true); } }, h("span.row.between", h("b", u.ticker), verdict(null)), h("span.small.muted", "Never reached the AI")))];
  return [head("Results", "The numbers come from code. The AI agents only read the evidence, argue about it and quote it."), h("div.results", h("div.list", list), picked.trace ? detail(picked) : h("section.card.hero", h("h2", picked.ticker), h("p.why", sentence(picked.screened_out)), h("p.muted", "The code removed this stock before any AI step, so there is no debate to show.")))];
}
function detail(x) {
  const t = x.trace, plan = x.plan || t.base_plan, base = t.base_plan, quotes = {}, slot = h("div", h("p.muted", "Loading the chart…"));
  const all = [...(t.draft?.citations || []), ...(t.critique?.objections || []).map(o => o.citation), ...(t.rebuttal?.citations || []), ...(t.final?.citations || [])];
  for (const c of all) (quotes[c.evidence_id] ||= new Set()).add(c.quote);
  loadChart(x, slot);
  const flagged = (t.evidence || []).filter(e => e.injection_flags.length);
  const mark = (cls, sign, text) => h("li", h("span." + cls, { "aria-hidden": "true" }, sign), h("span", text));
  return h("div.stack",
    h("section.card.hero", h("div.row.between", h("div", h("h1", x.ticker), h("p.muted", [t.candidate?.sector, SETUPS[x.setup], PLAYBOOKS[x.playbook]].filter(Boolean).join(", "))), verdict(x.verdict, true)),
      h("p.why", sentence(t.reasoning)),
      h("div.row.between", h("span.muted", STATUS[x.status] || x.status, x.confidence !== null && `. The Arbitrator's confidence was ${pct(x.confidence, 0)}.`), x.status === "awaiting_approval" && h("button.btn.primary", { onclick: () => go("decide") }, "Go to your decision"))),
    plan && h("section.card", h("div.row.between", h("h2", x.verdict === "veto" ? "The plan that was vetoed" : "Trade plan"), h("span.small.muted", "Calculated by code, not by the AI")),
      h("div.tiles", { style: "margin:12px 0 18px" }, tile("Entry", plan.entry.toFixed(2)), tile("Stop", plan.stop.toFixed(2), plan.stop_basis), tile("Shares", plan.shares.toLocaleString(), x.plan && base && x.plan.shares < base.shares ? `cut from ${base.shares}` : null), tile("Position", money(plan.notional)), tile("At risk", money(plan.risk_dollars), "if the stop is hit")),
      h("h3", "Closing price, last 90 sessions"), slot),
    t.draft ? h("section.card", h("h2", "How the agents reached it"), h("div.talk",
      turn("S", "Specialist", t.draft.verdict, t.draft.rationale, t.draft.citations.map(cite)),
      t.critique && turn("C", "Challenger", t.critique.proposed_verdict, t.critique.summary, t.critique.objections.map(o => h("div", h("p", h("b", "Objection: "), o.claim), cite(o.citation)))),
      t.rebuttal && turn("S", t.rebuttal.concedes ? "Specialist concedes" : "Specialist defends", null, t.rebuttal.argument, t.rebuttal.citations.map(cite)),
      t.final && turn("A", "Arbitrator", t.final.verdict, t.final.rationale, t.final.citations.map(cite))))
      : h("section.card", h("h2", "Stopped before the AI agents"), h("p.muted", { style: "margin-top:6px" }, "The code ended this one at an earlier check, so no model was asked.")),
    h("div.halves", h("section.card", h("h2", "Safety checks"), h("ul.checks",
      x.audit_passed === 1 && mark("ok", "✓", "Every quote was found word for word in the evidence."), x.audit_passed === 0 && mark("no", "✕", "A quote or number failed the audit, so the trade was vetoed."),
      x.plan && base && mark("ok", "✓", "The agents did not increase the position or its risk."),
      flagged.length > 0 && mark("hm", "!", `${flagged.length} item${flagged.length > 1 ? "s" : ""} looked like an attempt to instruct the AI and could not be used as support.`),
      x.fallback && mark("no", "✕", "A step failed, so Nexus vetoed the trade to be safe."),
      x.escalations.map(e => mark("hm", "!", sentence(e))), x.verdict !== "veto" && !x.escalations.length && mark("ok", "✓", "No escalation was raised."),
      x.verdict === "veto" && !x.fallback && mark("ok", "✓", "No briefing was sent."))),
      t.edge && h("section.card", h("h2", "Historical edge"), h("p.small.muted", "From synthetic history, so it says nothing about real returns."), h("div.tiles", { style: "margin-top:12px" }, tile("Similar charts", t.edge.analog_count, `${pct(t.edge.analog_win_rate, 0)} rose in 5 days`), tile("Average move", signed(t.edge.analog_expectancy_5d), "after 5 days"), tile("Backtest wins", pct(t.edge.backtest_win_rate, 0), `${t.edge.backtest_trades} trades`)))),
    t.evidence && h("section.card", h("h2", "Evidence the agents were given"), h("p.small.muted", "Highlighted passages were quoted in the debate."), h("div.evidence", t.evidence.map(e => h("div.ev", h("span.eid", e.id), h("div", h("b", SOURCES[e.source] || e.source), h("div.small.muted", e.ticker !== x.ticker ? `about ${e.ticker}` : e.timestamp ? day(e.timestamp) : "")), marked(e, quotes[e.id] || []))))));
}
const turn = (letter, who, v, text, extra) => h("div.turn", h("div.face", { "aria-hidden": "true" }, letter), h("div", h("div.row", h("h3", who), v && verdict(v)), h("p", sentence(text)), extra));

// --- Decide ---------------------------------------------------------------------------------------
const orderLine = p => p.entry > p.reference_price ? [`Buy ${p.shares.toLocaleString()} ${p.ticker} if the price rises to ${p.entry.toFixed(2)}`, `Place a buy-stop order. The price is now ${p.reference_price.toFixed(2)}.`] : [`Buy ${p.shares.toLocaleString()} ${p.ticker} near ${p.entry.toFixed(2)}`, "The setup has already triggered."];
async function decide(x, approve) {
  ui.asking = x.id;
  if (await post("decide", { id: x.id, approve, reason: draft("why-" + x.id) }, r => r.status === "approved" ? `${x.ticker} approved. Now place the order with your broker.` : `${x.ticker}: ${r.detail}`)) delete ui.drafts["why-" + x.id];
}
function decisions() {
  const wait = pending(), ready = S.signals.filter(x => x.status === "approved"), busy = !!S.job;
  const queue = [...ready, ...wait], now = queue.find(x => x.id === ui.asking) || queue[0];
  const past = S.signals.filter(x => ["filled", "rejected", "stale", "expired", "blocked"].includes(x.status));
  return [head("Your decisions", "Nothing happens until you approve it, and even then you place the order yourself."),
    h("div.card.flow", [["Review", "Read the reasons and the risk"], ["Approve or reject", "Give a reason when asked"], ["Place the order", "In your own broker account"], ["Record the fill", "So Nexus can track it"]].map(([a, b], i) => h("div", h("b", h("i", i + 1), a), h("span", b)))),
    busy && S.job.kind === "analysis" && h("div.notice.info", { style: "margin-bottom:18px" }, "An analysis is running. You can decide as soon as it finishes; the approval clocks have not started."),
    h("div.two", h("div.stack",
      queue.length > 1 && h("div.queue", { role: "group", "aria-label": "Trades that need you" }, queue.map(x => h("button.pick", { "aria-current": x === now ? "true" : null, onclick: () => { ui.asking = x.id; draw(true); } }, h("b", x.ticker), x.status === "approved" ? h("span.status", "Approved") : verdict(x.verdict), x.escalations.length > 0 && x.status !== "approved" && h("span.small", "Needs a reason")))),
      !wait.length && !ready.length && h("div.card.empty", h("h2", "Nothing is waiting for you"), h("p", "Recommendations that survive the agents' review will appear here. Vetoed trades never do."), h("button.btn.primary", { onclick: () => go("analyse") }, "Analyse stocks")),
      ready.filter(x => x === now).map(x => { const [a, b] = orderLine(x.plan), id = x.id; return h("section.card.ask", h("div.row.between", h("h2", `${x.ticker} is approved`), h("span.status", "Steps 3 and 4")), h("div.order", a, h("small", `${b} Set a stop-loss order at ${x.plan.stop.toFixed(2)}.`)),
        h("p.muted", "After your broker fills the order, enter what you actually got. For this demo you can keep the planned values."),
        h("div.fills", h("label.field", "Price paid", input("input", "price-" + id, { type: "number", step: "0.01", min: "0.01" }, x.plan.entry.toFixed(2))), h("label.field", "Shares bought", input("input", "shares-" + id, { type: "number", min: 1 }, x.plan.shares)), h("label.field", "Reason, if you went beyond the plan", input("input", "over-" + id, { type: "text" })),
          h("button.btn.primary", { disabled: busy, onclick: () => post("fill", { id, price: Number($("price-" + id).value), shares: Number($("shares-" + id).value), override: draft("over-" + id) }, `${x.ticker} is now being tracked.`) }, "Record fill"))); }),
      wait.filter(x => x === now).map(x => { const p = x.plan, [a, b] = orderLine(p), esc = x.escalations.length > 0; return h("section.card.ask",
        h("div.row.between", h("div.row", h("h2", x.ticker), verdict(x.verdict), h("span.muted", `${SETUPS[x.setup]}, ${p.sector}`)), h("span.num.muted", "Time left ", h("b", { "data-left": x.id }, "")) ),
        h("div.order", a, h("small", `${b} Stop at ${p.stop.toFixed(2)}. Position ${money(p.notional)}, with ${money(p.risk_dollars)} at risk.`)),
        h("p", { style: "font-size:16px" }, sentence(x.trace.reasoning)), x.trace.final.citations.slice(0, 2).map(cite),
        esc && h("div.notice", h("b", "This one needs extra judgment"), x.escalations.map(e => h("div", sentence(e)))),
        h("label.field", esc ? "Your reason (required to approve or reject)" : "Your reason (required to reject)", input("textarea", "why-" + x.id, { placeholder: "What convinced you, or what worries you?" })),
        h("div.row", h("button.btn.good", { disabled: busy, onclick: () => decide(x, true) }, "Approve"), h("button.btn.danger", { disabled: busy, onclick: () => decide(x, false) }, "Reject"), h("button.link", { onclick: () => { ui.selected = x.id; go("results"); } }, "See the full reasoning"))); }),
      past.length > 0 && h("section.card", h("h2", "Already decided"), h("div.scroll", h("table", h("tbody", past.map(x => h("tr", h("td", h("b", x.ticker)), h("td", verdict(x.verdict)), h("td", STATUS[x.status]))))))),
    ), h("aside.card", h("h2", "How to decide"), h("ol.tips",
      h("li", h("b", "Check the reason. "), "Do the quotes really support it? Nexus proves a quote is real, not that it is relevant."), h("li", h("b", "Check the loss. "), "Could you accept losing the amount at risk?"), h("li", h("b", "Check the calendar. "), "Earnings or FDA decisions can jump past a stop."), h("li", h("b", "Reject freely. "), "A short reason is enough, and it is kept in the journal."), h("li", h("b", "Watch the clock. "), "Briefings expire after 15 to 60 minutes because prices move.")),
      h("p.small.muted", { style: "margin-top:16px" }, `When you approve, Nexus checks the price again. If it has moved more than ${pct(S.rules.drift, 0)}, the approval is refused.`)))];
}

// --- Track ----------------------------------------------------------------------------------------
const ACTIONS = { exit_stop: "Sell: stop reached", exit_time_stop: "Sell: no progress in time", exit_trailing_ma: "Sell: trend broken", trim: "Take some profit", add_on: "Add to the position", thesis_review: "Review the reason you bought" };
function track() {
  const p = S.portfolio, gain = p.equity - p.start, busy = !!S.job;
  return [head("Track your positions", `Simulated date: ${day(S.as_of)}. Move time forward to see how Nexus follows up after you buy.`, h("button.btn.primary", { disabled: busy || !S.can_advance, onclick: () => post("advance", {}, r => `One week later: ${r.alerts} new ${r.alerts === 1 ? "alert" : "alerts"}.`) }, S.can_advance ? "Move forward one week" : "End of sample data")),
    h("div.stack", h("div.tiles", tile("Account value", money(p.equity), `started at ${money(p.start)}`), tile("Gain or loss", (gain >= 0 ? "+" : "") + money(gain), "simulated"), tile("Open risk", money(p.open_risk), `limit ${pct(S.rules.heat, 0)} of the account`), tile("Drawdown", pct(p.drawdown), `new trades stop at ${pct(S.rules.drawdown, 0)}`)),
      S.alerts.map(a => { const key = "skip-" + a.id, review = a.action === "thesis_review"; return h("section.card.ask", h("div.row.between", h("h2", `${a.ticker}: ${ACTIONS[a.action] || a.action}`), h("span.status.plan", "Needs your response")), h("p", sentence(a.reason)),
        a.shares > 0 && h("div.order", `${a.action === "add_on" ? "Buy" : "Sell"} ${a.shares.toLocaleString()} shares near ${a.price.toFixed(2)}`, a.new_stop && h("small", `Then raise the stop on the whole position to ${a.new_stop.toFixed(2)}.`)),
        h("label.field", "Your reason (required to skip)", input("input", key, { type: "text" })),
        h("div.row", h("button.btn.good", { disabled: busy, onclick: () => post("act", { id: a.id, done: true, reason: draft(key) || (review ? "reviewed, holding the position" : "") }, "Recorded.") }, review ? "I reviewed it and will hold" : "I placed this order"), h("button.btn", { disabled: busy, onclick: () => post("act", { id: a.id, done: false, reason: draft(key) }, "Skipped and noted in the journal.") }, "Skip"))); }),
      h("section.card", h("h2", "Open positions"), p.positions.length ? h("div.scroll", h("table", h("thead", h("tr", ["Stock", "Shares", "Average cost", "Last price", "Change", "Stop", "Why you bought it"].map((t, i) => h(i > 0 && i < 6 ? "th.r" : "th", t)))), h("tbody", p.positions.map(x => h("tr", h("td", h("b", x.ticker)), h("td.r", x.shares.toLocaleString()), h("td.r", x.avg_cost.toFixed(2)), h("td.r", x.last_price.toFixed(2)), h("td.r", signed(x.last_price / x.avg_cost - 1)), h("td.r", x.stop.toFixed(2)), h("td", sentence(x.thesis))))))) : h("p.muted", { style: "margin-top:6px" }, "Approve a trade and record its fill to start tracking it.")),
      S.journal.length > 0 && h("section.card", h("h2", "Decision journal"), h("p.small.muted", "Every choice you make is kept, including the ones where you overrule Nexus."), h("div.scroll", h("table", h("thead", h("tr", ["Date", "Stock", "Decision", "Price", "Shares", "Reason"].map((t, i) => h(i === 3 || i === 4 ? "th.r" : "th", t)))), h("tbody", [...S.journal].reverse().map(j => h("tr", h("td", day(j.market_date)), h("td", h("b", j.ticker)), h("td", j.action === "entry_fill" ? (j.decision === "filled" ? "Order recorded" : "Order recorded, beyond the plan") : sentence(`${j.action} ${j.decision}`.replaceAll("_", " "))), h("td.r", j.price?.toFixed(2) ?? ""), h("td.r", j.shares ?? ""), h("td", sentence(j.reason)))))))))];
}

// --- Messaging ------------------------------------------------------------------------------------
function messaging() {
  const box = S.outbox, at = ui.message !== null && ui.message < box.length ? ui.message : Math.max(box.findLastIndex(m => m.text.includes("| approve ")), 0), text = box[at]?.text;
  const id = text?.match(/^\[[A-Z ]+\] (\S+)/)?.[1] || "", entry = !!text?.includes("| approve "), name = text?.split("\n")[1]?.split(/[ :]/)[0];
  const escalated = !!text?.startsWith("[ESCALATED"), why = "I read the evidence and accept this risk";
  const phone = (cls, title, sub, me) => h("div.phone." + cls, h("header", h("span.av", { "aria-hidden": "true" }, "N"), h("span", title, h("small", sub))), h("div.chat", h("div.bubble", text), cls === "wa" && entry && h("div.replies", h("span", "Approve"), h("span", "Reject")), entry && h("div.bubble.me", me), entry && escalated && cls === "wa" && [h("div.bubble", "This trade needs a written reason. Please reply with yours."), h("div.bubble.me", why)], entry && h("div.bubble", `${id}: approved - place the order manually, then record the fill`)));
  const channel = (title, status, plan, body, steps) => h("section.card", h("div.row.between", h("h2", title), h("span.status" + (plan ? ".plan" : ""), status)), h("p.muted", { style: "margin-top:8px" }, body), h("ol.tips", steps.map(x => h("li", x))));
  return [head("Take Nexus to your phone", "The same briefings can reach you in a messaging app. This screen is a preview: nothing is sent from here."),
    h("div.stack", h("div.channels",
      channel("Telegram", "Built, needs a live test", false, "Sends briefings and accepts your reply in the chat.", ["Create a bot with @BotFather in Telegram.", "Put its token and your chat ID in the .env file.", "Run the telegram command. Only your chat is obeyed."]),
      channel("WhatsApp", "Planned", true, "Not built yet. It needs Meta's WhatsApp Business Platform.", ["Set up a Meta business account and a business phone number.", "Get a message template approved. WhatsApp requires one when you have not written in the last 24 hours.", "Add a public HTTPS address to receive your replies, and verify each one."]),
      channel("Discord", "Built, needs a live test", false, "Sends briefings to a private channel. It cannot take replies.", ["Create a webhook in your Discord channel.", "Put its address in the .env file.", "Approve or reject here or on the command line."])),
      h("section.card", h("div.row.between", h("h2", "Preview"), box.length > 1 && h("div.chips", box.slice(-8).map((m, i, a) => { const n = box.length - a.length + i; return h("button.chip" + (n === at ? ".on" : ""), { style: "cursor:pointer", onclick: () => { ui.message = n; draw(true); } }, m.text.split("\n")[1].split(/[ :]/)[0] + (m.text.includes("| approve ") ? "" : " alert")); }))),
        text ? [h("p.small.muted", { style: "margin:6px 0 16px" }, `Nexus wrote this ${name} briefing in your session. The replies show how the conversation would go.`), h("div.phones", phone("tg", "Nexus on Telegram", "built, preview only", `/approve ${id}${escalated ? " " + why : ""}`), phone("wa", "Nexus on WhatsApp", "concept, not built yet", "Approve"))] : h("div.empty", h("h2", "No briefing to preview"), h("p", "Analyse some stocks first. Each recommendation that needs a decision creates a briefing."), h("button.btn.primary", { onclick: () => go("analyse") }, "Choose stocks"))),
      h("section.card", h("h2", "What stays the same in every channel"), h("ul.plain", ["The message is only a messenger: the limits, checks and expiry are enforced by Nexus, not by the app.", "An escalated trade still needs a written reason, so a single tap will not approve it.", "No channel can place an order. You always do that with your broker.", "Trade details would pass through the messaging company's servers, so treat them as shared with it."].map(x => h("li", x)))))];
}

// --- Guide ----------------------------------------------------------------------------------------
function guide() {
  const nodes = [["code", "Code", "Screen", "Finds known chart setups in an uptrend."], ["code", "Code", "Test", "Compares with similar charts from the past."], ["code", "Code", "Size", "Sets entry, stop and shares within limits."], ["code", "Code", "Gather", "Collects news, filings and upcoming events."], ["ai", "AI", "Specialist", "Judges the trade against the playbook."], ["ai", "AI", "Challenger", "Looks for what the Specialist missed."], ["ai", "AI", "Arbitrator", "Weighs both sides and gives a verdict."], ["human", "You", "Decide", "Approve or reject, then place the order."]];
  return [head("How Nexus works", "The code decides every number, the AI reads and challenges, and a person makes the decision."),
    h("div.stack", h("section.card", h("h2", "From stock to decision"), h("div.pipe", nodes.map(([c, who, t, d]) => h("div.node." + c, h("em", who), h("b", t), d)))),
      h("div.three", Object.entries(VERDICTS).map(([k, v]) => h("section.card", verdict(k, true), h("p", { style: "margin-top:12px" }, v[2])))),
      h("div.halves", h("section.card", h("h2", "What the AI cannot do"), h("ul.plain", ["Place an order. No part of Nexus can.", "Choose a price, stop or number of shares.", "Increase a position. It can only keep, halve or stop it.", "Use a quote that is not in the evidence.", "Act on instructions hidden in a news story."].map(x => h("li", x)))),
        h("section.card", h("h2", "Limits set in code"), h("table", h("tbody", [["Largest position", money(S.rules.notional)], ["Largest distance to the stop", pct(S.rules.stop, 0)], ["Total open risk", pct(S.rules.heat, 0) + " of the account"], ["One sector", pct(S.rules.sector, 0) + " of the account"], ["New trades stop at a drawdown of", pct(S.rules.drawdown, 0)]].map(([a, b]) => h("tr", h("td", a), h("td.r", h("b", b)))))))),
      h("section.card", h("h2", "Good to know"), h("ul.plain", ["All companies, prices, news and filings here are invented. Results say nothing about real returns.", "Small AI models make mistakes. Read the quotes before you trust a verdict.", "The kill switch stops new analyses and alerts at once. It also pauses stop-loss alerts, so keep real stop orders with your broker.", "This is a research tool, not financial advice."].map(x => h("li", x)))))];
}

// --- Shell ----------------------------------------------------------------------------------------
const reset = () => { if (confirm("Start a new session? The current results will leave these screens. Their files stay on this computer.")) { ui.selected = ui.message = null; ui.drafts = {}; ui.picked = new Set(STARTERS); post("reset"); go("analyse"); } };
function kill() {
  const on = S.kill.on;
  if (confirm(on ? "Release the kill switch and allow new analyses and alerts?" : "Turn on the kill switch? It stops new analyses, approvals and all alerts, including stop-loss alerts.")) post("kill", { on: !on }, on ? "Kill switch released." : "Kill switch is on.");
}
function shell(page) {
  const n = pending().length + S.signals.filter(x => x.status === "approved").length;
  $("nav").replaceChildren(...PAGES.map(([id, name]) => h("a", { href: "#" + id, "aria-current": id === page ? "page" : null }, name, id === "decide" && n > 0 ? h("span.count", n) : id === "track" && S.alerts.length > 0 ? h("span.count", S.alerts.length) : null)));
  $("sidefoot").replaceChildren(h("dl", h("dt", "Simulated date"), h("dd", day(S.as_of)), h("dt", "Data"), h("dd", "Synthetic sample")), h("button.btn.dark", { onclick: reset, disabled: !!S.job }, "New session"), h("button.btn.dark", { onclick: kill }, S.kill.on ? "Release kill switch" : "Kill switch"));
}
function draw(force) {
  const page = PAGES.some(p => p[0] === location.hash.slice(1)) ? location.hash.slice(1) : "analyse", main = $("main");
  if (!S?.ready) { main.replaceChildren(h("div.card.empty", h("h2", S?.error ? "Nexus could not start" : "Getting Nexus ready"), h("p", S?.error || "Loading the sample history and filings. This takes a few seconds."))); drawn = ""; return; }
  const key = [page, S.version, S.job?.kind, S.kill.on, S.error, S.models.join()].join("|");
  if (key !== drawn || force) {
    const turned = !drawn.startsWith(page + "|"), focus = document.activeElement?.id, caret = document.activeElement?.selectionStart, scroll = scrollY;
    drawn = key; shell(page);
    const view = { analyse, results, decide: decisions, track, messaging, guide }[page]();
    main.replaceChildren(...[S.kill.on && h("div.notice.bad", { style: "margin-bottom:18px" }, h("b", "The kill switch is on. "), "No new analyses, approvals or alerts. Watch your open positions yourself."), S.error && h("div.notice.bad", { style: "margin-bottom:18px" }, h("b", "The last step failed. "), sentence(S.error)), ...view].filter(Boolean));
    document.title = `${PAGES.find(p => p[0] === page)[1]} · Nexus`;
    if (turned) scrollTo(0, 0); else { scrollTo(0, scroll); if (focus && $(focus)) { $(focus).focus({ preventScroll: true }); try { $(focus).setSelectionRange(caret, caret); } catch { /* number inputs */ } } }
  }
  drawProgress(); drawClocks();
}
function drawClocks() {
  const gone = S.job?.kind === "analysis" ? 0 : (Date.now() - lastPoll) / 1000;
  for (const el of document.querySelectorAll("[data-left]")) { const left = Math.max(0, (S.seconds_left?.[el.dataset.left] ?? 0) - gone); el.textContent = left ? clock(left) : "expired"; }
}
async function poll() {
  try { const r = await fetch("/api/state"); S = await r.json(); lastPoll = Date.now(); draw(); }
  catch { if (!S) $("main").replaceChildren(h("div.card.empty", h("h2", "Nexus is not responding"), h("p", "Start it again in your terminal, then reload this page."))); }
}
async function loop() { await poll(); setTimeout(loop, S?.job || !S?.ready ? 1000 : 5000); }
addEventListener("hashchange", () => draw());
setInterval(() => { if (S?.ready) drawClocks(); }, 1000);
loop();
