// =====================================================
// Price Predictor page: charts + predict + random button
// Charts are drawn in the browser (Chart.js) from the model results,
// so no image files are needed (works on Vercel too).
// =====================================================
const DATA = JSON.parse(document.getElementById("mlData").textContent);
const $ = (id) => document.getElementById(id);
const FIELDS = ["category", "brand", "availability", "rating", "discount_pct", "stock"];
const COLORS = { teal: "#2dd4bf", sky: "#38bdf8", indigo: "#6366f1", amber: "#fbbf24", pink: "#f472b6" };

// ---------- charts ----------
function showEmpty(canvasId, message) {
  const box = $(canvasId).parentElement;
  box.innerHTML = `<div class="empty">${message}</div>`;
}

function gradient(ctx, from, to) {
  const g = ctx.createLinearGradient(0, 0, 0, 300);
  g.addColorStop(0, from);
  g.addColorStop(1, to);
  return g;
}

function drawCharts() {
  if (typeof Chart === "undefined") {
    ["chHist", "chClf", "chReg", "chScatter", "chImp"].forEach((id) =>
      showEmpty(id, "Chart.js could not load. Check your internet connection and refresh."));
    return;
  }
  Chart.defaults.font.family = 'Inter, "Segoe UI", Roboto, Arial, sans-serif';
  Chart.defaults.maintainAspectRatio = false;
  Chart.defaults.color = "#8fa0bd";
  Chart.defaults.borderColor = "#243350";
  Chart.defaults.plugins.tooltip.backgroundColor = "#0a1121";
  Chart.defaults.plugins.tooltip.borderColor = "#243350";
  Chart.defaults.plugins.tooltip.borderWidth = 1;
  Chart.defaults.plugins.tooltip.padding = 10;

  const charts = DATA.charts || {};

  // 1. price distribution
  const drawHist = (h) => new Chart($("chHist"), {
    type: "bar",
    data: { labels: h.labels, datasets: [{ label: "Products", data: h.counts, borderRadius: 6,
      backgroundColor: (c) => gradient(c.chart.ctx, COLORS.teal, "rgba(99,102,241,.55)") }] },
    options: { plugins: { legend: { display: false } },
      scales: { x: { title: { display: true, text: "Price ($)" }, ticks: { maxRotation: 45 } },
                y: { title: { display: true, text: "Products" }, beginAtZero: true } } },
  });
  if (charts.price_hist) {
    drawHist(charts.price_hist);
  } else {  // model saved before charts were stored: ask the server
    fetch("/ml/api/price-distribution").then((r) => r.json()).then((h) => {
      if (h.error) throw new Error(h.error);
      drawHist(h);
    }).catch(() => showEmpty("chHist", "Run <code>python ml_pipeline.py</code> once to save this chart's data."));
  }

  // 2. classifier comparison
  const clf = DATA.classification;
  new Chart($("chClf"), {
    type: "bar",
    data: { labels: clf.map((m) => m.model), datasets: [
      { label: "Default", data: clf.map((m) => m.default_cv), backgroundColor: "rgba(143,160,189,.55)", borderRadius: 6 },
      { label: "Tuned (GridSearchCV)", data: clf.map((m) => m.tuned_cv), backgroundColor: COLORS.teal, borderRadius: 6 }] },
    options: { scales: { y: { beginAtZero: true, max: 1, title: { display: true, text: "CV accuracy" } } } },
  });

  // 3. regressor comparison
  const reg = DATA.regression;
  new Chart($("chReg"), {
    type: "bar",
    data: { labels: reg.map((m) => m.model), datasets: [
      { label: "Default", data: reg.map((m) => m.default_cv), backgroundColor: "rgba(143,160,189,.55)", borderRadius: 6 },
      { label: "Tuned (GridSearchCV)", data: reg.map((m) => m.tuned_cv), backgroundColor: COLORS.amber, borderRadius: 6 }] },
    options: { scales: { y: { beginAtZero: true, title: { display: true, text: "CV RMSE ($)" } } } },
  });

  // 4. actual vs predicted
  if (charts.actual_vs_pred && charts.actual_vs_pred.length) {
    const pts = charts.actual_vs_pred;
    const max = Math.max(...pts.map((p) => Math.max(p.x, p.y)));
    new Chart($("chScatter"), {
      type: "scatter",
      data: { datasets: [
        { label: "Test products", data: pts, backgroundColor: "rgba(45,212,191,.75)", pointRadius: 5, pointHoverRadius: 7 },
        { label: "Perfect prediction", type: "line", data: [{ x: 0, y: 0 }, { x: max, y: max }],
          borderColor: COLORS.pink, borderDash: [6, 5], pointRadius: 0, borderWidth: 2 }] },
      options: { scales: { x: { title: { display: true, text: "Actual price ($)" } },
                           y: { title: { display: true, text: "Predicted price ($)" } } } },
    });
  } else {
    showEmpty("chScatter", "Run <code>python ml_pipeline.py</code> once to save this chart's data.");
  }

  // 5. feature importance
  if (charts.importance && charts.importance.length) {
    const imp = charts.importance;
    new Chart($("chImp"), {
      type: "bar",
      data: { labels: imp.map((i) => i.feature.replace("_", " ")), datasets: [
        { label: "Share of importance", data: imp.map((i) => +(i.value * 100).toFixed(1)),
          backgroundColor: [COLORS.teal, COLORS.sky, COLORS.indigo, COLORS.amber, COLORS.pink, "#a3e635"], borderRadius: 6 }] },
      options: { indexAxis: "y", plugins: { legend: { display: false },
        tooltip: { callbacks: { label: (c) => ` ${c.parsed.x}%` } } },
        scales: { x: { title: { display: true, text: "Importance (%)" }, beginAtZero: true } } },
    });
  } else {
    showEmpty("chImp", "Run <code>python ml_pipeline.py</code> once to save this chart's data.");
  }
}

// ---------- prediction result ----------
const money = (n) => "$" + Number(n).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const esc = (v) => String(v).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function countUp(el, target) {
  const start = performance.now(), dur = 700;
  const step = (now) => {
    const t = Math.min(1, (now - start) / dur), eased = 1 - Math.pow(1 - t, 3);
    el.textContent = money(target * eased);
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function showResult({ input, prediction }, showInputs) {
  const box = $("result");
  const probs = DATA.tiers.map((t) => {
    const p = Math.round((prediction.probabilities[t] || 0) * 100);
    return `<div class="prob"><span>${t}</span><div class="bar"><i data-w="${p}"></i></div><span>${p}%</span></div>`;
  }).join("");
  const chosen = showInputs ? `<div class="chosen">${FIELDS.map((k) =>
    `<span>${k.replace("_", " ")}: <b>${esc(input[k])}</b></span>`).join("")}</div>` : "";
  box.innerHTML = `<div class="pop"><div class="eyebrow">Estimated price</div>
    <div class="price" id="priceNum">$0.00</div>
    <span class="tier ${esc(prediction.tier)}">${esc(prediction.tier)} price tier</span>${probs}${chosen}</div>`;
  countUp($("priceNum"), prediction.price);
  requestAnimationFrame(() => box.querySelectorAll(".bar i").forEach((i) => (i.style.width = i.dataset.w + "%")));
}

function showError(message) {
  $("result").innerHTML = `<div class="placeholder">${esc(message)}</div>`;
}

// ---------- form + random button ----------
$("predictForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = Object.fromEntries(FIELDS.map((k) => [k, $("f_" + k).value]));
  try {
    const res = await fetch("/ml/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error);
    showResult(data, false);
  } catch (err) {
    showError(err.message || "Something went wrong.");
  }
});

$("randomBtn").addEventListener("click", async () => {
  const btn = $("randomBtn");
  btn.disabled = true;
  btn.classList.add("rolling");
  try {
    const res = await fetch("/ml/api/random");
    const data = await res.json();
    if (!res.ok) throw new Error(data.error);
    FIELDS.forEach((k) => {  // put the random values into the form so the user can tweak them
      const el = $("f_" + k);
      if (el.tagName === "SELECT" && ![...el.options].some((o) => o.value === String(data.input[k]))) {
        el.add(new Option(data.input[k], data.input[k]));
      }
      el.value = data.input[k];
    });
    showResult(data, true);
  } catch (err) {
    showError(err.message || "Could not get a random product.");
  } finally {
    setTimeout(() => btn.classList.remove("rolling"), 500);
    btn.disabled = false;
  }
});

drawCharts();
