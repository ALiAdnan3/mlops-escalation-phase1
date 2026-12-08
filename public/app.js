// UI for the escalation service (docs/contracts.md section 2). Owner: B. Vanilla JS, no build step.
// API base: same origin on Vercel; for local work open  index.html?api=http://localhost:8000
"use strict";

const API = (() => {
  const p = new URLSearchParams(location.search).get("api");
  if (p) return p.replace(/\/+$/, "");
  return location.port === "5173" ? "http://localhost:8000" : "";
})();
const ORDER_RE = /\b([A-Z]\d{4})\b/i;
const $ = (id) => document.getElementById(id);
let last = null; // {request_id, query, escalate}

// ---------------------------------------------------------------- helpers
function el(tag, attrs = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else n.setAttribute(k, v);
  }
  for (const c of children) n.append(c);
  return n;
}
const pct = (x) => `${(x * 100).toFixed(1)}%`;
const ms = (x) => `${Math.round(x)} ms`;
const pretty = (s) => String(s ?? "").replace(/_/g, " ");

async function call(path, body) {
  let res;
  try {
    res = await fetch(API + path, body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
  } catch {
    throw new Error("Can't reach the service. Is it running?");
  }
  let data = null;
  try { data = await res.json(); } catch { /* non-JSON error page */ }
  if (res.ok) return data;
  if (res.status === 422) {
    const d = data && data.detail;
    const msg = Array.isArray(d) ? d.map((e) => e.msg).join("; ") : d;
    throw new Error(`Please check your message: ${msg || "invalid input"}.`);
  }
  if (res.status === 429) throw new Error("Too many requests. Please wait a moment and try again.");
  if (res.status === 503) throw new Error("The model is still loading. Please try again in a few seconds.");
  throw new Error(`The service answered with an error (${res.status}).`);
}

function showError(msg) {
  $("error").textContent = msg;
  $("error").hidden = !msg;
}

// ---------------------------------------------------------------- health
async function loadHealth() {
  try {
    const h = await call("/health");
    $("status-dot").className = "dot " + (h.status === "ok" ? "ok" : "bad");
    const v = h.model ? `model v${h.model.version}` : "no model";
    $("status-text").textContent = `${h.status === "ok" ? "Online" : "Degraded"} · ${v}`;
    $("model-line").textContent = h.model
      ? `Model version ${h.model.version} · data ${h.model.data_version} · loaded ${h.head_loaded_at || "?"} · LLM replies ${h.llm.enabled ? "on" : "off"}`
      : "";
  } catch (e) {
    $("status-dot").className = "dot bad";
    $("status-text").textContent = "Offline";
  }
}

// ---------------------------------------------------------------- renderers
function renderDecision(r) {
  const p = r.prediction;
  const badge = $("badge");
  badge.className = "badge " + (p.escalate ? "esc" : "keep");
  badge.textContent = p.escalate ? "⚠ Escalate to a human" : "✓ Bot answers";
  const fill = $("prob-fill");
  fill.className = "prob-fill" + (p.escalate ? " esc" : "");
  fill.style.width = pct(Math.min(1, Math.max(0, p.probability)));
  $("prob-threshold").style.left = pct(p.threshold);
  $("threshold-label").textContent = `threshold ${p.threshold.toFixed(2)}`;
  $("prob-caption").textContent =
    `Escalation probability ${p.probability.toFixed(3)} is ${p.escalate ? "at or above" : "below"} ` +
    `the threshold ${p.threshold.toFixed(3)}, so the ${p.escalate ? "message goes to a human" : "bot replies"}.`;
  $("intent").textContent = pretty(p.intent);
  $("intent-conf").textContent = `${p.intent_confidence.toFixed(3)} cosine`;
  $("ticket-row").hidden = !r.ticket_id;
  $("ticket").textContent = r.ticket_id || "";
  $("latency").textContent = `${ms(r.latency_ms)} · model v${p.model.version}`;
  $("fb-msg").textContent = "";
  $("fb-up").disabled = $("fb-down").disabled = false;
}

function renderReply(r) {
  $("reply-text").textContent = r.reply;
  const tag = $("reply-tag");
  tag.textContent = r.reply_path === "llm" ? "LLM" : "template";
  tag.className = "tag" + (r.reply_path === "llm" ? " llm" : "");
  const notes = {
    llm_disabled: "Template reply (LLM wording is switched off).",
    timeout: "Template reply: the LLM took too long.",
    error: "Template reply: the LLM call failed.",
    empty: "Template reply: the LLM returned nothing.",
    placeholder_leak: "Template reply: the LLM output was rejected.",
    daily_cap: "Template reply: today's LLM budget is used up.",
    rate_cap: "Template reply: too many LLM replies from you this minute.",
  };
  $("reply-note").textContent = r.reply_path === "llm"
    ? "Worded by the LLM from the retrieved answers and the tool result."
    : (notes[r.fallback_reason] || "Template reply.");
}

function renderTool(r) {
  const body = $("tool-body");
  body.replaceChildren();
  $("tool-sim").hidden = !r.tool;
  if (!r.tool) {
    body.append(el("p", { class: "meta", text: r.prediction.escalate
      ? "No tool runs for escalated messages; a hand-off ticket was created instead."
      : "No tool matches this intent." }));
    return;
  }
  body.append(el("div", { class: "tool-name mono", text: r.tool.name + "()" }));
  const dl = el("dl", { class: "kv" });
  const add = (k, v) => dl.append(el("dt", { text: k }), el("dd", { class: "mono", text: v }));
  add("order_number", r.tool.args.order_number ?? "—");
  for (const [k, v] of Object.entries(r.tool.result || {})) {
    add(k, Array.isArray(v) ? v.join(", ") : v === null ? "—" : String(v));
  }
  body.append(dl);
}

function renderMatches(matches) {
  const ol = $("matches");
  ol.replaceChildren();
  matches.forEach((m, i) => {
    const text = el("p", { class: "match-text clamp", text: m.text });
    const more = el("button", { class: "more", type: "button", text: "Show more" });
    more.addEventListener("click", () => {
      const open = text.classList.toggle("clamp");
      more.textContent = open ? "Show more" : "Show less";
    });
    const bar = el("span");
    bar.style.width = pct(Math.max(0, Math.min(1, m.score)));
    ol.append(el("li", { class: "match" },
      el("div", { class: "match-head" },
        el("span", { class: "meta", text: `#${i + 1}` }),
        el("span", { class: "match-intent", text: pretty(m.intent) }),
        el("span", { class: "score", title: `cosine ${m.score.toFixed(3)}` }, bar),
        el("span", { class: "meta mono", text: m.score.toFixed(3) })),
      text, more));
    requestAnimationFrame(() => { more.hidden = text.scrollHeight <= text.clientHeight + 1; });
  });
}

function renderExplain(x) {
  const heat = $("heat");
  heat.replaceChildren();
  $("explain-latency").textContent = `${ms(x.latency_ms)} · base ${x.base_probability.toFixed(3)}`;
  const max = Math.max(1e-6, ...x.tokens.map((t) => Math.abs(t.delta)));
  for (const t of x.tokens) {
    const a = Math.min(1, Math.abs(t.delta) / max) * 0.85;
    const rgb = t.delta < 0 ? "var(--heat-esc)" : "var(--heat-keep)";
    const s = el("span", {
      class: "tok", role: "listitem", text: t.text,
      title: `removing "${t.text}" changes the probability by ${t.delta >= 0 ? "+" : ""}${t.delta.toFixed(4)}`,
      "aria-label": `${t.text}: ${t.delta < 0 ? "towards" : "away from"} escalation, ${Math.abs(t.delta).toFixed(3)}`,
    });
    s.style.background = `rgba(${rgb}, ${a.toFixed(3)})`;
    if (a > 0.5) s.style.color = "#fff";
    heat.append(s);
  }
}

// ---------------------------------------------------------------- actions
async function submit(ev) {
  if (ev) ev.preventDefault();
  const query = $("query").value.trim();
  if (!query) { showError("Please type a message first."); $("query").focus(); return; }
  let order = $("order").value.trim();
  if (!order) {                                   // pick up "A1002" typed in the message
    const m = query.match(ORDER_RE);
    if (m) { order = m[1].toUpperCase(); $("order").value = order; }
  }
  const body = { query, ...(order ? { fields: { order_number: order } } : {}) };
  showError("");
  $("send").disabled = true;
  $("send").firstChild.textContent = "Thinking… ";
  try {
    const [r, x] = await Promise.allSettled([call("/reply", body), call("/explain", { query })]);
    if (r.status === "rejected") throw r.reason;
    const res = r.value;
    last = { request_id: res.request_id, query, escalate: res.prediction.escalate };
    renderDecision(res);
    renderReply(res);
    renderTool(res);
    renderMatches(res.prediction.matches);
    if (x.status === "fulfilled") renderExplain(x.value);
    else { $("heat").replaceChildren(el("p", { class: "meta", text: "Explanation unavailable: " + x.reason.message })); }
    $("results").hidden = false;
  } catch (e) {
    showError(e.message);
  } finally {
    $("send").disabled = false;
    $("send").firstChild.textContent = "Send ";
  }
}

async function feedback(correct) {
  if (!last) return;
  $("fb-up").disabled = $("fb-down").disabled = true;
  try {
    await call("/feedback", {
      request_id: last.request_id, query: last.query, predicted_escalate: last.escalate,
      correct_escalate: correct ? last.escalate : !last.escalate, comment: null,
    });
    $("fb-msg").textContent = "Thanks, feedback saved.";
  } catch (e) {
    $("fb-msg").textContent = e.message;
    $("fb-up").disabled = $("fb-down").disabled = false;
  }
}

// ---------------------------------------------------------------- wiring
$("ask-form").addEventListener("submit", submit);
$("query").addEventListener("input", () => { $("count").textContent = `${$("query").value.length} / 500`; });
$("query").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) submit(e); });
document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => {
  $("query").value = c.dataset.q;
  $("order").value = "";
  $("query").dispatchEvent(new Event("input"));
  submit();
}));
$("fb-up").addEventListener("click", () => feedback(true));
$("fb-down").addEventListener("click", () => feedback(false));
loadHealth();
