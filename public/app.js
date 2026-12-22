"use strict";

const API_BASE = String(window.APP_CONFIG?.apiBaseUrl || "").replace(/\/+$/, "");
const PAGE_SIZE = 50;
const $ = (selector) => document.querySelector(selector);
const state = { rows: [], decisions: {}, page: 1, review: 30, block: 70, source: "", categories: [] };

function showNotice(message, kind = "error") {
  const notice = $("#notice");
  notice.textContent = message;
  notice.className = `notice ${kind}`;
}

function clearNotice() {
  $("#notice").className = "notice hidden";
  $("#notice").textContent = "";
}

function apiUrl(path) {
  return `${API_BASE}${path}`;
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(apiUrl(path), options);
  } catch {
    throw new Error("Could not reach the scoring API. Check its deployment URL and availability.");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof body.detail === "string" ? body.detail : `Request failed (${response.status}).`;
    throw new Error(detail);
  }
  return body;
}

function setApiStatus(online, text) {
  $("#api-status").textContent = text;
  $("#api-status").classList.toggle("online", online);
}

function currentDecision(risk) {
  if (risk < state.review) return "Approve";
  if (risk > state.block) return "Block";
  return "Review";
}

function renderRiskResult(score) {
  const decision = currentDecision(score);
  const card = $("#single-result");
  card.innerHTML = `<div class="result-score">${score.toFixed(1)}%</div><div class="result-copy"><strong>Estimated fraud risk</strong><small>Based on the selected transaction features.</small></div><span class="decision ${decision.toLowerCase()}">Decision: ${decision}</span>`;
  card.classList.remove("hidden");
}

function toLocalDate() {
  const date = new Date();
  const local = new Date(date.getTime() - date.getTimezoneOffset() * 60000);
  return local.toISOString().slice(0, 10);
}

function fillCategories(categories) {
  state.categories = categories;
  const select = $("#category");
  select.replaceChildren(...categories.map((category) => {
    const option = document.createElement("option");
    option.value = category;
    option.textContent = category.replaceAll("_", " ");
    return option;
  }));
}

function renderQueue() {
  const flagged = state.rows
    .filter((row) => row.risk_score >= state.review)
    .sort((left, right) => right.risk_score - left.risk_score);
  const pages = Math.max(1, Math.ceil(flagged.length / PAGE_SIZE));
  state.page = Math.min(state.page, pages);
  const summary = $("#queue-summary");
  summary.classList.toggle("hidden", state.rows.length === 0);
  if (state.rows.length === 0) return;
  summary.innerHTML = `<span>${state.rows.length.toLocaleString()} transactions scored</span><strong>${flagged.length.toLocaleString()} flagged at current threshold</strong>`;
  $("#download").disabled = flagged.length === 0;
  const start = (state.page - 1) * PAGE_SIZE;
  const rows = flagged.slice(start, start + PAGE_SIZE);
  const table = document.createElement("table");
  table.innerHTML = "<thead><tr><th>#</th><th>Time</th><th>Category</th><th>Amount</th><th>Age</th><th>Distance</th><th>Risk</th><th>Decision</th></tr></thead>";
  const tbody = document.createElement("tbody");
  rows.forEach((row) => {
    const tr = document.createElement("tr");
    const values = [
      row.row_number,
      row.transaction_time,
      row.category,
      `$${row.amount.toFixed(2)}`,
      row.customer_age,
      `${row.distance_km.toFixed(1)} km`,
      `${row.risk_score.toFixed(1)}%`,
    ];
    values.forEach((value) => {
      const td = document.createElement("td");
      td.textContent = String(value);
      tr.append(td);
    });
    const decisionCell = document.createElement("td");
    const select = document.createElement("select");
    select.setAttribute("aria-label", `Review decision for row ${row.row_number}`);
    ["Pending", "Confirmed fraud", "False alarm"].forEach((value) => {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = value;
      option.selected = (state.decisions[row.row_number] || "Pending") === value;
      select.append(option);
    });
    select.addEventListener("change", () => { state.decisions[row.row_number] = select.value; });
    decisionCell.append(select);
    tr.append(decisionCell);
    tbody.append(tr);
  });
  table.append(tbody);
  const wrap = $("#queue-table-wrap");
  wrap.replaceChildren(table);
  if (flagged.length > PAGE_SIZE) {
    const pagination = document.createElement("div");
    pagination.className = "pagination";
    const previous = document.createElement("button");
    previous.textContent = "← Previous";
    previous.disabled = state.page === 1;
    previous.addEventListener("click", () => { state.page -= 1; renderQueue(); });
    const next = document.createElement("button");
    next.textContent = "Next →";
    next.disabled = state.page === pages;
    next.addEventListener("click", () => { state.page += 1; renderQueue(); });
    const label = document.createElement("span");
    label.textContent = `Page ${state.page} of ${pages}`;
    pagination.append(previous, label, next);
    wrap.append(pagination);
  }
  wrap.classList.remove("hidden");
  renderDashboard();
}

function csvEscape(value) {
  const text = String(value ?? "");
  return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

function downloadDecisions() {
  const flagged = state.rows.filter((row) => row.risk_score >= state.review)
    .sort((left, right) => right.risk_score - left.risk_score);
  const columns = ["row_number", "transaction_time", "category", "amount", "customer_age", "city_population", "distance_km", "risk_score", "Review decision"];
  const csv = [columns.map(csvEscape).join(","), ...flagged.map((row) => [
    row.row_number, row.transaction_time, row.category, row.amount, row.customer_age,
    row.city_population, row.distance_km.toFixed(3), row.risk_score.toFixed(3),
    state.decisions[row.row_number] || "Pending",
  ].map(csvEscape).join(","))].join("\r\n");
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  link.download = "fraud_review_decisions.csv";
  link.click();
  URL.revokeObjectURL(link.href);
}

function renderDashboard() {
  const hasData = state.rows.length > 0;
  $("#dashboard-empty").classList.toggle("hidden", hasData);
  $("#dashboard-content").classList.toggle("hidden", !hasData);
  $("#dashboard-source").textContent = hasData ? `Dashboard data: ${state.source}` : "Score the included synthetic sample or upload your own CSV.";
  if (!hasData) return;
  const flagged = state.rows.filter((row) => row.risk_score >= state.review);
  $("#metric-total").textContent = state.rows.length.toLocaleString();
  $("#metric-flagged").textContent = flagged.length.toLocaleString();
  $("#metric-high").textContent = state.rows.filter((row) => row.risk_score > state.block).length.toLocaleString();

  const categoryCounts = new Map();
  flagged.forEach((row) => categoryCounts.set(row.category, (categoryCounts.get(row.category) || 0) + 1));
  const topCategories = [...categoryCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8);
  const maxCategory = Math.max(1, ...topCategories.map(([, count]) => count));
  const chart = $("#category-chart");
  chart.replaceChildren();
  if (!topCategories.length) {
    chart.textContent = "No transactions meet the review threshold.";
  }
  topCategories.forEach(([category, count]) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    const name = document.createElement("span");
    name.textContent = category.replaceAll("_", " ");
    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = `${(count / maxCategory) * 100}%`;
    track.append(fill);
    const total = document.createElement("strong");
    total.textContent = String(count);
    row.append(name, track, total);
    chart.append(row);
  });

  const bins = Array(10).fill(0);
  state.rows.forEach((row) => { bins[Math.min(9, Math.floor(row.risk_score / 10))] += 1; });
  const maxBin = Math.max(1, ...bins);
  const histogram = $("#risk-chart");
  histogram.replaceChildren();
  bins.forEach((count, index) => {
    const bar = document.createElement("div");
    bar.className = "histogram-bar";
    bar.title = `${index * 10}-${(index + 1) * 10}%: ${count} transactions`;
    bar.style.height = `${Math.max(count ? 3 : 0, (count / maxBin) * 100)}%`;
    histogram.append(bar);
  });
}

function setQueue(rows, source) {
  state.rows = rows;
  state.source = source;
  state.decisions = {};
  state.page = 1;
  renderQueue();
  renderDashboard();
}

document.querySelectorAll(".tab").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((tab) => tab.classList.toggle("active", tab === button));
    document.querySelectorAll(".panel").forEach((panel) => panel.classList.toggle("active", panel.id === `panel-${button.dataset.tab}`));
    clearNotice();
  });
});

$("#review-threshold").addEventListener("input", (event) => {
  state.review = Number(event.target.value);
  if (state.block <= state.review) {
    state.block = Math.min(100, state.review + 1);
    $("#block-threshold").value = String(state.block);
    $("#block-value").textContent = String(state.block);
  }
  $("#review-value").textContent = String(state.review);
  renderQueue();
  renderDashboard();
});

$("#block-threshold").addEventListener("input", (event) => {
  state.block = Math.max(Number(event.target.value), state.review + 1);
  event.target.value = String(state.block);
  $("#block-value").textContent = String(state.block);
  renderDashboard();
});

$("#transaction-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  clearNotice();
  const form = new FormData(event.currentTarget);
  const date = String(form.get("date"));
  const time = String(form.get("time"));
  const payload = {
    trans_date_trans_time: `${date}T${time}:00`,
    category: String(form.get("category")),
    amt: Number(form.get("amt")),
    city_pop: Number(form.get("city_pop")),
    customer_age: Number(form.get("customer_age")),
    lat: Number(form.get("lat")),
    long: Number(form.get("long")),
    merch_lat: Number(form.get("merch_lat")),
    merch_long: Number(form.get("merch_long")),
  };
  const button = event.currentTarget.querySelector("button[type=submit]");
  button.disabled = true;
  button.textContent = "Scoring…";
  try {
    const result = await request("/api/score", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderRiskResult(result.risk_score);
  } catch (error) {
    showNotice(error.message);
  } finally {
    button.disabled = false;
    button.innerHTML = 'Check risk <span aria-hidden="true">→</span>';
  }
});

$("#csv-file").addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  clearNotice();
  const data = new FormData();
  data.append("file", file);
  showNotice(`Scoring ${file.name}…`, "info");
  try {
    const result = await request("/api/score/csv", { method: "POST", body: data });
    setQueue(result.rows, file.name);
    showNotice(`${result.rows.length.toLocaleString()} transactions scored.`, "info");
  } catch (error) {
    showNotice(error.message);
  } finally {
    event.target.value = "";
  }
});

$("#download").addEventListener("click", downloadDecisions);
$("#load-sample").addEventListener("click", async () => {
  clearNotice();
  const button = $("#load-sample");
  button.disabled = true;
  button.textContent = "Scoring sample…";
  try {
    const response = await fetch("/sample_queue.csv");
    if (!response.ok) throw new Error("The bundled sample CSV could not be loaded.");
    const data = new FormData();
    data.append("file", await response.blob(), "sample_queue.csv");
    const result = await request("/api/score/csv", { method: "POST", body: data });
    setQueue(result.rows, "sample_queue.csv");
    showNotice("Synthetic sample transactions scored.", "info");
  } catch (error) {
    showNotice(error.message);
  } finally {
    button.disabled = false;
    button.textContent = "Load sample data";
  }
});

const upload = $(".upload");
["dragenter", "dragover"].forEach((name) => upload.addEventListener(name, (event) => {
  event.preventDefault();
  upload.classList.add("dragover");
}));
["dragleave", "drop"].forEach((name) => upload.addEventListener(name, (event) => {
  event.preventDefault();
  upload.classList.remove("dragover");
  if (name === "drop" && event.dataTransfer.files.length) {
    const file = event.dataTransfer.files[0];
    const input = $("#csv-file");
    const transfer = new DataTransfer();
    transfer.items.add(file);
    input.files = transfer.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  }
}));

$("#transaction-form").elements.date.value = toLocalDate();
$("#review-threshold").addEventListener("change", () => clearNotice());
$("#block-threshold").addEventListener("change", () => clearNotice());

async function initialize() {
  if (!API_BASE) {
    setApiStatus(false, "API URL not configured");
    showNotice("Set API_BASE_URL in the Vercel project settings, then redeploy. The Python scoring API must be deployed separately.", "error");
    return;
  }
  try {
    const [health, categoryData] = await Promise.all([request("/api/health"), request("/api/categories")]);
    fillCategories(categoryData.categories);
    setApiStatus(health.status === "ok", "Online");
  } catch (error) {
    setApiStatus(false, "Unavailable");
    showNotice(error.message);
  }
}

initialize();
