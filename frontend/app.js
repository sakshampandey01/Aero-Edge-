/* AeroEdge Split-Screen Mission Console — WebSocket Client & Telemetry UI */

const canvasLeft = document.getElementById("canvas-left");
const ctxLeft = canvasLeft.getContext("2d");
const canvasRight = document.getElementById("canvas-right");
const ctxRight = canvasRight.getContext("2d");

const wsDot = document.getElementById("ws-dot");
const modePill = document.getElementById("mode-pill");
const sourceSelect = document.getElementById("source-select");
const optModelSelect = document.getElementById("opt-model-select");
const btnPlay = document.getElementById("btn-play");
const btnStep = document.getElementById("btn-step");
const btnSahi = document.getElementById("btn-sahi");
const chkClahe = document.getElementById("chk-clahe");
const chkHeatmap = document.getElementById("chk-heatmap");
const chkObb = document.getElementById("chk-obb");
const sliderConf = document.getElementById("slider-conf");
const lblConf = document.getElementById("lbl-conf");
const sliderHaze = document.getElementById("slider-haze");
const lblHaze = document.getElementById("lbl-haze");
const btnDrawRoi = document.getElementById("btn-draw-roi");
const btnClearRoi = document.getElementById("btn-clear-roi");
const btnReset = document.getElementById("btn-reset");
const roiHint = document.getElementById("roi-hint");
const fileUpload = document.getElementById("file-upload");
const alertFeed = document.getElementById("alert-feed");
const stillBanner = document.getElementById("still-banner");

let ws = null;
let playing = true;
let drawingRoi = false;
let roiPoints = [];

// ---------------------------------------------------------------------------
// Live Chart.js graphs
// ---------------------------------------------------------------------------

const MAX_POINTS = 40;
const labelsBuf = [];

const latencyChart = new Chart(document.getElementById("chart-latency"), {
  type: "line",
  data: {
    labels: labelsBuf,
    datasets: [
      { label: "Baseline FP32 (ms)", data: [], borderColor: "#94a3b8", borderWidth: 1.8, tension: 0.25, pointRadius: 0 },
      { label: "Optimized Right (ms)", data: [], borderColor: "#38bdf8", borderWidth: 2.0, tension: 0.25, pointRadius: 0 },
    ],
  },
  options: {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    scales: {
      x: { display: false },
      y: { beginAtZero: true, ticks: { color: "#94a3b8", font: { size: 10 } }, grid: { color: "#1e293b" } },
    },
    plugins: { legend: { labels: { color: "#cbd5e1", font: { size: 10 } } } },
  },
});

const countChart = new Chart(document.getElementById("chart-counts"), {
  type: "line",
  data: {
    labels: labelsBuf,
    datasets: [
      { label: "Baseline Det", data: [], borderColor: "#f59e0b", borderWidth: 1.8, tension: 0.25, pointRadius: 0 },
      { label: "Optimized Det", data: [], borderColor: "#10b981", borderWidth: 2.0, tension: 0.25, pointRadius: 0 },
    ],
  },
  options: {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    scales: {
      x: { display: false },
      y: { beginAtZero: true, ticks: { color: "#94a3b8", font: { size: 10 } }, grid: { color: "#1e293b" } },
    },
    plugins: { legend: { labels: { color: "#cbd5e1", font: { size: 10 } } } },
  },
});

function pushChartPoint(frameId, baseMs, optMs, baseDet, optDet) {
  labelsBuf.push(`#${frameId}`);
  latencyChart.data.datasets[0].data.push(baseMs);
  latencyChart.data.datasets[1].data.push(optMs);
  countChart.data.datasets[0].data.push(baseDet);
  countChart.data.datasets[1].data.push(optDet);
  if (labelsBuf.length > MAX_POINTS) {
    labelsBuf.shift();
    latencyChart.data.datasets.forEach((d) => d.data.shift());
    countChart.data.datasets.forEach((d) => d.data.shift());
  }
  latencyChart.update();
  countChart.update();
}

// ---------------------------------------------------------------------------
// Canvas rendering
// ---------------------------------------------------------------------------

function drawBase64ToCanvas(b64, canvas, ctx, drawPendingRoi = false) {
  if (!b64) return;
  const img = new Image();
  img.onload = () => {
    if (canvas.width !== img.naturalWidth || canvas.height !== img.naturalHeight) {
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
    }
    ctx.drawImage(img, 0, 0);
    if (drawPendingRoi && drawingRoi && roiPoints.length > 0) {
      ctx.save();
      ctx.strokeStyle = "#facc15";
      ctx.fillStyle = "rgba(250, 204, 21, 0.18)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      roiPoints.forEach(([nx, ny], idx) => {
        const px = nx * canvas.width;
        const py = ny * canvas.height;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      if (roiPoints.length >= 3) ctx.closePath();
      ctx.stroke();
      if (roiPoints.length >= 3) ctx.fill();
      ctx.restore();
    }
  };
  img.src = "data:image/jpeg;base64," + b64;
}

function renderAlerts(alerts) {
  if (!alerts || alerts.length === 0) return;
  if (alertFeed.querySelector(".italic")) alertFeed.innerHTML = "";
  alerts.slice(0, 6).forEach((a) => {
    const row = document.createElement("div");
    row.className = "flex items-center justify-between bg-rose-950/50 border border-rose-800/60 rounded px-2 py-1";
    row.innerHTML = `<span class="text-rose-200 font-medium">#${a.track_id} ${a.class} → ${a.zone}</span><span class="text-rose-300 badge">${a.dwell_sec.toFixed(1)}s • ${a.time}</span>`;
    alertFeed.prepend(row);
  });
  while (alertFeed.children.length > 30) {
    alertFeed.removeChild(alertFeed.lastChild);
  }
}

// ---------------------------------------------------------------------------
// WebSocket connection
// ---------------------------------------------------------------------------

function sendCmd(payload) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

function populateSources(sources, activeId) {
  sourceSelect.innerHTML = "";
  sources.forEach((s) => {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = s.label;
    if (s.id === activeId) opt.selected = true;
    sourceSelect.appendChild(opt);
  });
}

function connect() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws/stream`);

  ws.onopen = () => {
    wsDot.classList.remove("bg-rose-500");
    wsDot.classList.add("bg-emerald-400");
  };

  ws.onclose = () => {
    wsDot.classList.remove("bg-emerald-400");
    wsDot.classList.add("bg-rose-500");
    setTimeout(connect, 1500);
  };

  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    if (msg.type === "status") {
      populateSources(msg.data.sources, msg.data.active_source);
      if (stillBanner) {
        stillBanner.classList.toggle("hidden", Boolean(msg.data.is_continuous_video));
      }
      return;
    }
    if (msg.type !== "frame") return;

    if (stillBanner) {
      stillBanner.classList.toggle("hidden", Boolean(msg.is_continuous_video));
    }

    drawBase64ToCanvas(msg.left_jpg, canvasLeft, ctxLeft, false);
    drawBase64ToCanvas(msg.right_jpg, canvasRight, ctxRight, true);

    modePill.textContent = msg.mode;
    document.getElementById("left-size").textContent = `${msg.left.size_mb.toFixed(2)} MB`;
    document.getElementById("left-det").textContent = `${msg.left.det_count} det`;
    document.getElementById("left-lat").textContent = `P50 ${msg.left.p50_ms} / P95 ${msg.left.p95_ms} ms`;
    document.getElementById("left-fps").textContent = `${msg.left.fps} FPS`;

    document.getElementById("right-size").textContent = `${msg.right.size_mb.toFixed(2)} MB`;
    document.getElementById("right-det").textContent = `${msg.right.det_count} det / ${msg.right.track_count} trk`;
    document.getElementById("right-lat").textContent = `P50 ${msg.right.p50_ms} / P95 ${msg.right.p95_ms} ms`;
    document.getElementById("right-fps").textContent = `${msg.right.fps} FPS`;

    document.getElementById("clahe-badge").textContent =
      `haze=${msg.right.haze_score.toFixed(2)} | α=${msg.right.clahe_alpha.toFixed(2)}`;
    document.getElementById("telemetry-count").textContent = `${msg.telemetry_records} logs buffered`;

    pushChartPoint(msg.frame_id, msg.left.ms, msg.right.ms, msg.left.det_count, msg.right.det_count);
    renderAlerts(msg.alerts);
  };
}

// ---------------------------------------------------------------------------
// UI Controls
// ---------------------------------------------------------------------------

btnPlay.addEventListener("click", () => {
  playing = !playing;
  btnPlay.textContent = playing ? "Pause" : "Play";
  sendCmd({ action: playing ? "play" : "pause" });
});

btnStep.addEventListener("click", () => {
  playing = false;
  btnPlay.textContent = "Play";
  sendCmd({ action: "step" });
});

btnSahi.addEventListener("click", () => sendCmd({ action: "deep_scan_sahi" }));
chkClahe.addEventListener("change", () => sendCmd({ action: "toggle_clahe", value: chkClahe.checked }));
chkHeatmap.addEventListener("change", () => sendCmd({ action: "toggle_heatmap", value: chkHeatmap.checked }));
chkObb.addEventListener("change", () => sendCmd({ action: "toggle_obb", value: chkObb.checked }));
optModelSelect.addEventListener("change", () => sendCmd({ action: "set_opt_model", value: optModelSelect.value }));
sourceSelect.addEventListener("change", () => sendCmd({ action: "switch_source", value: sourceSelect.value }));

sliderConf.addEventListener("input", () => {
  lblConf.textContent = Number(sliderConf.value).toFixed(2);
  sendCmd({ action: "set_conf", value: Number(sliderConf.value) });
});

sliderHaze.addEventListener("input", () => {
  const v = Number(sliderHaze.value);
  lblHaze.textContent = `${Math.round(v * 100)}%`;
  sendCmd({ action: "set_haze", value: v });
});

btnDrawRoi.addEventListener("click", () => {
  if (!drawingRoi) {
    drawingRoi = true;
    roiPoints = [];
    btnDrawRoi.textContent = "Finish ROI";
    roiHint.classList.remove("hidden");
  } else {
    drawingRoi = false;
    btnDrawRoi.textContent = "Draw ROI";
    roiHint.classList.add("hidden");
    if (roiPoints.length >= 3) {
      sendCmd({ action: "set_roi", name: "Custom-Zone", points: roiPoints });
    }
  }
});

canvasRight.addEventListener("click", (ev) => {
  if (!drawingRoi) return;
  const rect = canvasRight.getBoundingClientRect();
  const nx = (ev.clientX - rect.left) / rect.width;
  const ny = (ev.clientY - rect.top) / rect.height;
  roiPoints.push([Math.max(0, Math.min(1, nx)), Math.max(0, Math.min(1, ny))]);
});

btnClearRoi.addEventListener("click", () => {
  roiPoints = [];
  drawingRoi = false;
  btnDrawRoi.textContent = "Draw ROI";
  roiHint.classList.add("hidden");
  sendCmd({ action: "clear_roi" });
});

btnReset.addEventListener("click", () => {
  labelsBuf.length = 0;
  latencyChart.data.datasets.forEach((d) => (d.data.length = 0));
  countChart.data.datasets.forEach((d) => (d.data.length = 0));
  latencyChart.update();
  countChart.update();
  alertFeed.innerHTML = `<div class="text-slate-500 italic">No active geofence alerts yet.</div>`;
  sendCmd({ action: "reset_telemetry" });
});

fileUpload.addEventListener("change", async () => {
  const file = fileUpload.files[0];
  if (!file) return;
  const res = await fetch("/api/upload", {
    method: "POST",
    headers: { "X-Filename": file.name },
    body: await file.arrayBuffer(),
  });
  if (res.ok) {
    const statusRes = await fetch("/api/status");
    const s = await statusRes.json();
    populateSources(s.sources, s.active_source);
    sendCmd({ action: "step" });
  }
});

connect();
