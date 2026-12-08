"use strict";

const examples = [
  { label: "Moon landing, 1969", text: "Apollo 11 landed on the Moon in 1969." },
  { label: "Moon landing, 1972", text: "Apollo 11 landed on the Moon in 1972." },
  { label: "Viral NASA post", text: 'US space agency NASA has added a 13th star sign named "Ophiuchus" to the zodiac.' },
  { label: "Prince and Nike", text: "The musician Prince put money into Nike back in 1971." },
  { label: "An open question", text: "Will Riverside launch a new ferry service next summer?" },
  { label: "NASA article link", url: "https://www.nasa.gov/history/july-20-1969-one-giant-leap-for-mankind/" }
];
const verdictLabels = { supported: "Supported", contradicted: "Contradicted", unverified: "Unverified" };
const providerNames = { gemini: "Gemini", groq: "Groq" };

const $ = (selector) => document.querySelector(selector);
const fields = { text: $("#article-text"), url: $("#article-url") };
const verdicts = Object.keys(verdictLabels);
const state = {
  mode: "text", engine: "standard", provider: null, providers: null, gemini: false, busy: false, result: null, error: null,
  replayClaim: "Wind turbines were the primary cause of the February 2021 Texas power outages.",
  replayDraft: null, keyBusy: false, keyRevision: 0
};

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
  return node;
}

function setMode(mode, moveFocus = false) {
  if (state.engine === "replay" && mode !== "text") return;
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

function changeEngine() {
  const previous = state.engine;
  const option = $("#engine").selectedOptions[0];
  state.provider = option.dataset.provider || null;
  state.engine = state.provider ? "react" : option.value;
  const live = $("#live");
  if (state.engine === "replay") {
    state.replayDraft = { mode: state.mode, text: fields.text.value, live: live.checked };
    setMode("text");
    fields.text.value = state.replayClaim;
    live.checked = false;
  } else if (previous === "replay") {
    const draft = state.replayDraft;
    fields.text.value = draft.text;
    live.checked = draft.live;
    setMode(draft.mode);
    state.replayDraft = null;
  }
  $("#provider-opt-in").checked = false;
  state.error = null;
  drawError();
  drawOptions();
}

function drawError() {
  $("#form-error").hidden = !state.error;
  $("#error-message").textContent = state.error?.message || "";
  $("#paste-fallback").hidden = !state.error?.offerPaste;
}

function drawOptions() {
  const live = $("#live").checked;
  const replay = state.engine === "replay";
  const react = state.engine === "react";
  const readerConsent = $("#provider-opt-in");
  const provider = providerNames[state.provider];
  const configured = state.providers?.[state.provider];
  const hintNode = $("#engine-hint");
  hintNode.hidden = state.engine === "standard";
  if (replay) {
    hintNode.textContent = "Simulation with scripted decisions. Run the saved Texas power outage example to inspect its tool actions.";
  } else if (react) {
    if (!state.providers) {
      hintNode.textContent = "Checking " + provider + " availability…";
    } else if (configured) {
      hintNode.textContent = "Checks the first candidate statement. If saved evidence is inconclusive, " + provider +
        " chooses which reviews to search and read automatically. Agent actions shows each step.";
    } else {
      hintNode.textContent = state.provider === "gemini"
        ? "Enter a key in Gemini settings to run live ReAct."
        : "Set GROQ_API_KEY before starting the app to run live ReAct.";
    }
  }
  let hint = live ? "Sends claim terms to external search services." : "Check against saved evidence only.";
  if (react && !live) hint = "Turn on Search online to run ReAct.";
  if (state.engine === "standard" && live && state.gemini) hint = "Sends claim terms to search services and sends claims and evidence to Gemini.";
  if (replay) hint = "Training replay uses the saved example offline.";
  $("#live-hint").textContent = hint;
  $("#provider-permission").hidden = !react;
  $("#consent-label").textContent = react ? "Allow " + provider + " to process the claim and evidence for this check." : "";
  $("#submit span").textContent = state.busy ? "Checking…" : replay ? "Run replay" : "Check claims";
  for (const node of document.querySelectorAll("#check-form button, #check-form textarea, #check-form input, #engine")) node.disabled = state.busy;
  for (const node of document.querySelectorAll(".example")) node.disabled = state.busy || replay;
  $("#tab-url").disabled = state.busy || replay;
  $("#live").disabled = state.busy || replay;
  fields.text.readOnly = replay;
  readerConsent.disabled = state.busy || !configured;
  $("#submit").disabled = state.busy || state.keyBusy || (react && (!configured || !readerConsent.checked || !live));
  for (const node of document.querySelectorAll("#gemini-form input, #gemini-form button")) {
    node.disabled = state.busy || state.keyBusy;
  }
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
  const meta = el("p", "source-details", details.join(", "));
  const snapshot = httpUrl(source.archive_url);
  if (snapshot && snapshot.href !== url?.href) {
    if (details.length) meta.append(". ");
    meta.append(externalLink(snapshot, "Archived copy", "source-title"));
  }
  if (meta.childNodes.length) item.append(meta);
  const match = source.similarity;
  if (match?.method === "cosine" && Number.isFinite(match.score) && match.score >= -1 && match.score <= 1) {
    const comparison = el("p", "similarity");
    comparison.append(el("strong", "", "Cosine similarity " + match.score.toFixed(2)), " (−1 to 1)");
    item.append(comparison);
    if (source.archived_claim) item.append(el("p", "archived-statement", "Archived statement: “" + source.archived_claim + "”"));
  }
  if (source.excerpt) item.append(el("p", "excerpt", source.excerpt));
  return item;
}

function drawTrace(steps, demo) {
  const trace = el("details", "trace");
  trace.open = true;
  trace.append(el("summary", "", demo ? "Simulated tool actions" : "Agent actions"));
  const actions = { search_reviews: "Search reviews", read_review: "Read a review", finish: "Finish", stop: "Stop" };
  const list = el("ol");
  for (const step of steps) {
    const item = el("li");
    item.append(el("strong", "", actions[step.action] || step.action));
    if (step.detail) item.append(document.createTextNode(". " + step.detail));
    list.append(item);
  }
  trace.append(list);
  return trace;
}

function drawClaim(row, index, demo) {
  const card = el("article", "claim");
  const verdict = verdicts.includes(row.verdict) ? row.verdict : "unverified";
  const meta = el("div", "claim-meta");
  meta.append(el("span", "claim-index", "Claim " + (index + 1)), el("span", "pill " + verdict, verdictLabels[verdict]));
  if (row.method) meta.append(el("span", "method", row.method));
  const body = el("div");
  body.append(el("h3", "", row.text));
  if (row.explanation) body.append(el("p", "explanation", row.explanation));
  if (Array.isArray(row.trace) && row.trace.length) body.append(drawTrace(row.trace, demo));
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
    const pending = state.engine === "replay" ? "Running the saved training replay…" : "Checking claims and gathering evidence…";
    hint.append(icon("search"), el("span", "", state.busy ? pending : "Your claim-by-claim findings and source links will appear here."));
    target.append(hint);
    return;
  }
  const result = state.result;
  const claims = Array.isArray(result.claims) ? result.claims : [];
  if (result.demo) target.append(el("p", "simulation", "Training simulation. The verdict and actions below replay the saved example."));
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
  claims.forEach((row, index) => target.append(drawClaim(row, index, result.demo)));
}

function drawExamples() {
  const container = $("#examples");
  container.replaceChildren();
  for (const example of examples) {
    const button = el("button", "example");
    button.type = "button";
    button.append(el("span", "", example.label));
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

function showError(message, field, offerPaste = false) {
  state.error = {message, offerPaste};
  drawError();
  if (field) field.focus();
}

async function submit(event) {
  event.preventDefault();
  if (state.busy || state.keyBusy) return;
  if (state.engine === "react" && (!state.providers?.[state.provider] || !$("#live").checked || !$("#provider-opt-in").checked)) {
    return showError("Live ReAct requires a configured " + providerNames[state.provider] + " key, Search online, and permission to send the claim and evidence.");
  }
  const field = fields[state.mode];
  let value = field.value.trim();
  if (!value) return showError(state.mode === "url" ? "Enter the full URL of a public article." : "Paste an article or claim to check.", field);
  if (Array.from(value).length > (state.mode === "text" ? 40000 : 2048)) return showError(state.mode === "text" ? "This input is over 40,000 characters. Check a smaller section." : "The article URL exceeds 2,048 characters.", field);
  if (state.mode === "url") {
    if (/^[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:[/?#]|$)/i.test(value)) value = "https://" + value;
    if (!httpUrl(value) || value.length > 2048) return showError("Enter a full public article URL, such as https://www.nasa.gov/…", field);
  }
  state.error = null;
  state.result = null;
  state.busy = true;
  drawError(); drawOptions(); drawReport();
  $("#announcement").textContent = state.engine === "replay" ? "Running training replay…" : "Checking claims and gathering evidence…";
  try {
    const input = { mode: state.mode, value, live: $("#live").checked, engine: state.engine };
    if (input.engine === "react") {
      input.provider = state.provider;
      input.provider_consent = $("#provider-opt-in").checked;
    }
    const response = await fetch("/api/check", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input)
    });
    const data = await response.json();
    if (!response.ok || !Array.isArray(data.claims)) {
      const detail = typeof data.error === "string" ? data.error : null;
      const fetchFailed = data.code === "article_fetch_failed" || (!data.code && /article|website|URL|page|redirect/i.test(detail || ""));
      showError(detail || "The check could not be completed. Please try again.", null, input.mode === "url" && fetchFailed);
      return;
    }
    state.result = { ...data, demo: data.demo === true || state.engine === "replay" };
  } catch {
    showError("Could not connect to the checker. Confirm that the local server is running, then try again.");
  } finally {
    state.busy = false;
    $("#provider-opt-in").checked = false;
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
$("#engine").addEventListener("change", changeEngine);
$("#provider-opt-in").addEventListener("change", drawOptions);
$("#paste-fallback").addEventListener("click", () => {
  setMode("text");
  fields.text.focus();
});
$("#check-form").addEventListener("submit", submit);
const geminiInput = $("#gemini-key");
const geminiStatus = $("#gemini-key-status");

function setGeminiStatus(status, message) {
  geminiStatus.dataset.state = status;
  geminiStatus.textContent = message;
}

async function updateGeminiKey(key) {
  if (state.keyBusy || state.busy) return;
  state.keyBusy = true;
  state.keyRevision += 1;
  setGeminiStatus("pending", key ? "Testing the Gemini connection…" : "Clearing the session key…");
  drawOptions();
  geminiInput.value = "";
  try {
    const response = await fetch("/api/gemini-key", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key })
    });
    const data = await response.json();
    if (!response.ok) {
      setGeminiStatus("error", data.error || "Gemini connection failed. Try again.");
      return;
    }
    state.gemini = data.configured;
    state.providers = { ...state.providers, gemini: data.configured };
    if (data.verified) {
      setGeminiStatus("success", "Connected to Gemini. This session is ready to run a check.");
    } else {
      setGeminiStatus("", data.configured ? "Session key cleared. The server still has a configured key." : "Session key cleared.");
    }
  } catch {
    setGeminiStatus("error", "The local checker could not update the Gemini settings. Confirm that On Record is running.");
  } finally {
    state.keyBusy = false;
    drawOptions();
  }
}

$("#gemini-form").addEventListener("submit", event => {
  event.preventDefault();
  if (geminiInput.value.trim()) updateGeminiKey(geminiInput.value);
});
$("#gemini-clear").addEventListener("click", () => updateGeminiKey(""));
drawExamples();
drawOptions();
drawReport();
fetch("/api/status").then((response) => response.ok ? response.json() : null).then((data) => {
  const providers = data?.react_providers || { gemini: false, groq: Boolean(data?.react) };
  if (!state.keyRevision) {
    state.gemini = Boolean(data?.gemini);
    if (data?.gemini_session_verified) setGeminiStatus("success", "Gemini is connected for this session.");
  }
  state.providers = { ...providers, gemini: state.gemini };
  if (typeof data?.replay_claim === "string" && data.replay_claim.trim()) {
    state.replayClaim = data.replay_claim;
    if (state.engine === "replay" && !state.busy) fields.text.value = state.replayClaim;
  }
  drawOptions();
}).catch(() => { state.providers = { gemini: state.gemini }; drawOptions(); });
