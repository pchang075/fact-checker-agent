"use strict";

const examples = [
  { label: "Moon landing, 1969", text: "Apollo 11 landed on the Moon in 1969." },
  { label: "Moon landing, 1972", text: "Apollo 11 landed on the Moon in 1972." },
  { label: "Viral NASA post", text: 'US space agency NASA has added a 13th star sign named "Ophiuchus" to the zodiac.' },
  { label: "An open question", text: "Will Riverside launch a new ferry service next summer?" },
  { label: "NASA article link", url: "https://www.nasa.gov/history/july-20-1969-one-giant-leap-for-mankind/" }
];
const verdictLabels = { supported: "Supported", contradicted: "Contradicted", unverified: "Unverified" };

const $ = (selector) => document.querySelector(selector);
const fields = { text: $("#article-text"), url: $("#article-url") };
const verdicts = Object.keys(verdictLabels);
const state = { mode: "text", gemini: false, busy: false, result: null, error: null };

function el(tag, className, value) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (value != null) node.textContent = value;
  return node;
}

function icon(id) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(ns, "use");
  use.setAttribute("href", "#i-" + id);
  svg.append(use);
  return svg;
}

function httpUrl(value) {
  try {
    const url = new URL(value);
    return ["http:", "https:"].includes(url.protocol) ? url : null;
  } catch { return null; }
}

function externalLink(url, title, className) {
  const node = el("a", className, title);
  node.href = url.href;
  node.target = "_blank";
  node.rel = "noopener noreferrer";
  node.append(icon("ext"));
  return node;
}

function setMode(mode, moveFocus = false) {
  state.mode = mode;
  for (const key of Object.keys(fields)) {
    const active = key === mode;
    const tab = $("#tab-" + key);
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
    $("#panel-" + key).hidden = !active;
  }
  state.error = null;
  drawError();
  if (moveFocus) $("#tab-" + mode).focus();
}

function drawError() {
  const node = $("#form-error");
  node.hidden = !state.error;
  node.textContent = state.error || "";
}

function drawOptions() {
  const live = $("#live").checked;
  let hint = "Check against saved evidence only.";
  if (live) {
    hint = state.gemini
      ? "Sends claim terms to search services and sends claims and evidence to Gemini."
      : "Sends claim terms to external search services.";
  }
  $("#live-hint").textContent = hint;
  $("#submit span").textContent = state.busy ? "Checking…" : "Check claims";
  for (const node of document.querySelectorAll("#check-form button, #check-form textarea, #check-form input, .example")) node.disabled = state.busy;
  $("#check-form").setAttribute("aria-busy", String(state.busy));
}

function relationText(relation) {
  const normalized = String(relation || "").toLowerCase().replaceAll(/[-_]/g, " ");
  const labels = { related: "Related source", candidate: "Related source", "related source": "Related source",
    "related review": "Related fact-check", "related fact check": "Related fact-check", cited: "Cited evidence",
    evidence: "Cited evidence", "cited evidence": "Cited evidence", "archived fact check": "Archived fact-check",
    "matched review": "Matched review", "primary source": "Primary source" };
  return labels[normalized] || verdictLabels[normalized] || relation || "";
}

function drawSource(source) {
  const item = el("li", "source");
  const url = httpUrl(source.url);
  const title = source.title || url?.hostname || source.publisher || "Open source";
  item.append(url ? externalLink(url, title, "source-title") : el("span", "source-title", title));
  const details = [source.publisher || url?.hostname, relationText(source.relation)].filter(Boolean);
  const meta = el("p", "source-details", details.join(" · "));
  const snapshot = httpUrl(source.archive_url);
  if (snapshot && snapshot.href !== url?.href) {
    if (details.length) meta.append(" · ");
    meta.append(externalLink(snapshot, "Archived copy", "source-title"));
  }
  if (meta.childNodes.length) item.append(meta);
  if (source.excerpt) item.append(el("p", "excerpt", source.excerpt));
  return item;
}

function drawClaim(row, index) {
  const card = el("article", "claim");
  const verdict = verdicts.includes(row.verdict) ? row.verdict : "unverified";
  const meta = el("div", "claim-meta");
  meta.append(el("span", "claim-index", "Claim " + (index + 1)), el("span", "pill " + verdict, verdictLabels[verdict]));
  if (row.method) meta.append(el("span", "method", "Method · " + row.method));
  const body = el("div");
  body.append(el("h3", "", row.text));
  if (row.explanation) body.append(el("p", "explanation", row.explanation));
  if (Array.isArray(row.sources) && row.sources.length) {
    body.append(el("p", "sources-label", "Sources"));
    const list = el("ul", "source-list");
    for (const source of row.sources) list.append(drawSource(source));
    body.append(list);
  }
  card.append(meta, body);
  return card;
}

function drawReport() {
  const target = $("#report-content");
  const label = $("#report-state");
  target.replaceChildren();
  if (state.busy || !state.result) {
    label.textContent = state.busy ? "Checking…" : "Awaiting input";
    const hint = el("p", "empty");
    hint.append(icon("search"), el("span", "", state.busy ? "Checking claims and gathering evidence…" : "Your claim-by-claim findings and source links will appear here."));
    target.append(hint);
    return;
  }
  const result = state.result;
  const claims = Array.isArray(result.claims) ? result.claims : [];
  label.textContent = Number.isInteger(result.eligible)
    ? "Reviewed " + (result.scanned ?? claims.length) + " of " + result.eligible + " candidate statements"
    : claims.length + " " + (claims.length === 1 ? "claim reviewed" : "claims reviewed");
  if (claims.length) {
    const counts = el("div", "summary");
    for (const verdict of verdicts) {
      const count = result.summary?.[verdict] ?? claims.filter((row) => row.verdict === verdict).length;
      counts.append(el("span", "pill " + verdict, count + " " + verdictLabels[verdict]));
    }
    target.append(counts);
  }
  if (result.url || result.title) {
    const node = el("p", "article-title");
    const url = httpUrl(result.url);
    const title = result.title || url?.hostname || "Submitted article";
    node.append(url ? externalLink(url, title, "source-title") : el("span", "", title));
    target.append(node);
  }
  const warnings = Array.isArray(result.warnings) ? result.warnings : [];
  if (result.truncated) target.append(el("p", "notice", "Only part of the input was reviewed. Check smaller sections to cover the remaining text."));
  for (const warning of warnings) target.append(el("p", "notice", warning));
  if (!claims.length) target.append(el("p", "empty", "No checkable claims were returned. Try a specific factual statement."));
  claims.forEach((row, index) => target.append(drawClaim(row, index)));
}

function drawExamples() {
  const container = $("#examples");
  container.replaceChildren();
  for (const example of examples) {
    const button = el("button", "example");
    button.type = "button";
    button.append(el("span", "", example.label), icon("arrow"));
    button.addEventListener("click", () => {
      const mode = example.url ? "url" : "text";
      setMode(mode);
      fields[mode].value = example.url || example.text;
      fields[mode].focus();
      $("#announcement").textContent = "Example loaded.";
    });
    container.append(button);
  }
}

function showError(message, field) {
  state.error = message;
  drawError();
  if (field) field.focus();
}

async function submit(event) {
  event.preventDefault();
  if (state.busy) return;
  const field = fields[state.mode];
  const value = field.value.trim();
  if (!value) return showError(state.mode === "url" ? "Enter the full URL of a public article." : "Paste an article or claim to check.", field);
  if (Array.from(value).length > (state.mode === "text" ? 40000 : 2048)) return showError(state.mode === "text" ? "This input is over 40,000 characters. Check a smaller section." : "The article URL exceeds 2,048 characters.", field);
  if (state.mode === "url" && !httpUrl(value)) return showError("Enter a full article URL starting with http:// or https://.", field);
  state.error = null;
  state.result = null;
  state.busy = true;
  drawError(); drawOptions(); drawReport();
  $("#announcement").textContent = "Checking claims and gathering evidence…";
  try {
    const response = await fetch("/api/check", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode: state.mode, value, live: $("#live").checked })
    });
    const data = await response.json();
    if (!response.ok || !Array.isArray(data.claims)) {
      const detail = typeof data.error === "string" ? data.error : null;
      showError(detail || "The check could not be completed. Please try again.");
      return;
    }
    state.result = data;
  } catch {
    showError("Could not connect to the checker. Confirm that the local server is running, then try again.");
  } finally {
    state.busy = false;
    drawOptions(); drawReport();
    $("#announcement").textContent = state.result ? "Evidence report ready." : "";
    if (state.result) $("#report").focus();
  }
}

for (const mode of Object.keys(fields)) {
  const tab = $("#tab-" + mode);
  tab.addEventListener("click", () => setMode(mode));
  tab.addEventListener("keydown", (event) => {
    const other = mode === "text" ? "url" : "text";
    const next = { ArrowRight: other, ArrowLeft: other, Home: "text", End: "url" }[event.key];
    if (next) { event.preventDefault(); setMode(next, true); }
  });
}
$("#live").addEventListener("change", drawOptions);
$("#check-form").addEventListener("submit", submit);
drawExamples();
drawOptions();
drawReport();
fetch("/api/status").then((response) => response.ok ? response.json() : null).then((data) => {
  if (data) { state.gemini = Boolean(data.gemini); drawOptions(); }
}).catch(() => {});
