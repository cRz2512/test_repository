const state = {
  roi: [],
  roiDirty: false,
  editing: false,
  dragIndex: -1,
  activeTab: "white",
  streamWidth: 1920,
  streamHeight: 1080,
  snapshotIntervalMs: 1000,
};

const canvas = document.querySelector("#roiCanvas");
const ctx = canvas.getContext("2d");
const videoShell = document.querySelector(".videoShell");
const statusText = document.querySelector("#statusText");
const plateList = document.querySelector("#plateList");
const eventsBody = document.querySelector("#eventsBody");
const streamImage = document.querySelector("#stream");

function normalizePlate(value) {
  return value.toUpperCase().replace(/[^A-Z0-9]/g, "");
}

function canvasSize() {
  const rect = videoShell.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  canvas.style.width = `${rect.width}px`;
  canvas.style.height = `${rect.height}px`;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return rect;
}

function drawRoi() {
  const rect = canvasSize();
  ctx.clearRect(0, 0, rect.width, rect.height);
  if (!state.roi.length) return;

  ctx.lineWidth = 2;
  ctx.strokeStyle = "#28b47c";
  ctx.fillStyle = "rgba(40, 180, 124, 0.18)";
  ctx.beginPath();
  state.roi.forEach((p, index) => {
    const x = p.x * rect.width;
    const y = p.y * rect.height;
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  for (const p of state.roi) {
    const x = p.x * rect.width;
    const y = p.y * rect.height;
    ctx.beginPath();
    ctx.fillStyle = "#f4cc6a";
    ctx.arc(x, y, 5, 0, Math.PI * 2);
    ctx.fill();
  }
}

function renderLists(data) {
  const values = state.activeTab === "block" ? data.blocklist : data.whitelist;
  plateList.innerHTML = "";
  for (const plate of values) {
    const row = document.createElement("div");
    row.className = "plateRow";
    row.innerHTML = `<span>${plate}</span><button title="Видалити" aria-label="Видалити ${plate}">×</button>`;
    row.querySelector("button").addEventListener("click", async () => {
      await fetch(`/api/list?type=${state.activeTab}&plate=${encodeURIComponent(plate)}`, { method: "DELETE" });
      await refresh();
    });
    plateList.append(row);
  }
}

function actionLabel(action) {
  if (action === "open") return "Відкрито";
  if (action === "block") return "Блок";
  return "Невідомо";
}

function renderEvents(events) {
  eventsBody.innerHTML = "";
  for (const ev of events) {
    const row = document.createElement("tr");
    row.innerHTML = `
      <td>${ev.ts || ""}</td>
      <td><strong>${ev.plate || ""}</strong></td>
      <td>${ev.confidence ?? 0}%</td>
      <td><span class="badge ${ev.action}">${actionLabel(ev.action)}</span></td>
    `;
    eventsBody.append(row);
  }
}

function renderStats(stats) {
  document.querySelector("#statTotal").textContent = stats.total ?? 0;
  document.querySelector("#statOpen").textContent = stats.opened ?? 0;
  document.querySelector("#statBlock").textContent = stats.blocked ?? 0;
  document.querySelector("#statUnknown").textContent = stats.unknown ?? 0;
}

async function refresh() {
  const response = await fetch("/api/state", { cache: "no-store" });
  const data = await response.json();
  state.streamWidth = data.streamWidth;
  state.streamHeight = data.streamHeight;
  if (!state.editing && !state.roiDirty) {
    state.roi = data.roi || [];
  }
  statusText.textContent = `Камера: ${data.cameraConnected ? "онлайн" : "немає сигналу"}`;
  statusText.style.color = data.cameraConnected ? "#74e2b2" : "#ff9b9b";
  renderStats(data.stats || {});
  renderLists(data);
  renderEvents(data.events || []);
  drawRoi();
}

async function loadUiConfig() {
  try {
    const response = await fetch("/api/config", { cache: "no-store" });
    const data = await response.json();
    state.snapshotIntervalMs = Math.max(250, data.snapshotIntervalMs || 1000);
  } catch {
    state.snapshotIntervalMs = 1000;
  }
}

function refreshSnapshot() {
  streamImage.src = `/snapshot.jpg?t=${Date.now()}`;
}

function pointFromEvent(event) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)),
    y: Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height)),
  };
}

function nearestRoiPoint(event) {
  const rect = canvas.getBoundingClientRect();
  const px = event.clientX - rect.left;
  const py = event.clientY - rect.top;
  let bestIndex = -1;
  let bestDistance = 18;
  state.roi.forEach((point, index) => {
    const dx = point.x * rect.width - px;
    const dy = point.y * rect.height - py;
    const distance = Math.hypot(dx, dy);
    if (distance < bestDistance) {
      bestDistance = distance;
      bestIndex = index;
    }
  });
  return bestIndex;
}

canvas.addEventListener("pointerdown", (event) => {
  if (!state.editing) return;
  event.preventDefault();

  const pointIndex = nearestRoiPoint(event);
  if (event.shiftKey) {
    if (pointIndex >= 0 && state.roi.length > 3) {
      state.roi.splice(pointIndex, 1);
      state.roiDirty = true;
      drawRoi();
    }
    return;
  }

  if (pointIndex >= 0) {
    state.dragIndex = pointIndex;
  } else {
    state.roi.push(pointFromEvent(event));
    state.dragIndex = state.roi.length - 1;
    state.roiDirty = true;
    drawRoi();
  }
  canvas.setPointerCapture(event.pointerId);
});

canvas.addEventListener("pointermove", (event) => {
  if (!state.editing || state.dragIndex < 0) return;
  event.preventDefault();
  state.roi[state.dragIndex] = pointFromEvent(event);
  state.roiDirty = true;
  drawRoi();
});

canvas.addEventListener("pointerup", (event) => {
  if (state.dragIndex >= 0) {
    canvas.releasePointerCapture(event.pointerId);
  }
  state.dragIndex = -1;
});

canvas.addEventListener("pointercancel", () => {
  state.dragIndex = -1;
});

document.querySelector("#roiEdit").addEventListener("click", () => {
  state.editing = !state.editing;
  state.dragIndex = -1;
  canvas.classList.toggle("editing", state.editing);
  document.querySelector("#roiEdit").classList.toggle("primary", state.editing);
});

document.querySelector("#roiSave").addEventListener("click", async () => {
  await fetch("/api/roi", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ points: state.roi }),
  });
  state.roiDirty = false;
  state.editing = false;
  state.dragIndex = -1;
  canvas.classList.remove("editing");
  document.querySelector("#roiEdit").classList.remove("primary");
  await refresh();
});

document.querySelector("#roiReset").addEventListener("click", () => {
  state.roi = [
    { x: 0.18, y: 0.48 },
    { x: 0.82, y: 0.48 },
    { x: 0.82, y: 0.72 },
    { x: 0.18, y: 0.72 },
  ];
  state.roiDirty = true;
  drawRoi();
});

document.querySelectorAll(".tabs button").forEach((button) => {
  button.addEventListener("click", async () => {
    state.activeTab = button.dataset.tab;
    document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("active", b === button));
    await refresh();
  });
});

document.querySelector("#plateForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = document.querySelector("#plateInput");
  const plate = normalizePlate(input.value);
  if (!plate) return;
  await fetch("/api/list", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ type: state.activeTab, plate }),
  });
  input.value = "";
  await refresh();
});

document.querySelector("#plateInput").addEventListener("input", (event) => {
  event.target.value = normalizePlate(event.target.value);
});

document.querySelector("#manualOpen").addEventListener("click", async () => {
  await fetch("/api/relay/open", { method: "POST" });
  await refresh();
});

window.addEventListener("resize", drawRoi);
loadUiConfig().then(() => {
  refreshSnapshot();
  setInterval(refreshSnapshot, state.snapshotIntervalMs);
});
refresh();
setInterval(refresh, 2500);
