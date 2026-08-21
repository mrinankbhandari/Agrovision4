// ============================================================
// AgriVision frontend logic
// Change this if your backend runs somewhere else (e.g. deployed URL)
// ============================================================
const API_BASE = "http://127.0.0.1:5000";

// ---- element refs ----
const video = document.getElementById("video");
const preview = document.getElementById("preview");
const viewfinderHint = document.getElementById("viewfinderHint");
const scanline = document.getElementById("scanline");
const captureCanvas = document.getElementById("captureCanvas");
const fileInput = document.getElementById("fileInput");

const captureBtn = document.getElementById("captureBtn");
const uploadBtn = document.getElementById("uploadBtn");
const scanAgainBtn = document.getElementById("scanAgainBtn");
const errorMsg = document.getElementById("errorMsg");

const scanPanel = document.getElementById("scanPanel");
const loadingPanel = document.getElementById("loadingPanel");
const loadingText = document.getElementById("loadingText");
const resultsPanel = document.getElementById("resultsPanel");

let currentStream = null;
let yieldChartInstance = null;

// ---- 1. Try to start the webcam on load ----
async function initCamera() {
  if (location.protocol === "file:") {
    viewfinderHint.textContent = "Open this app via a local web server to enable camera capture. Use http://127.0.0.1:5500 or VS Code Live Server.";
    captureBtn.disabled = true;
    return;
  }

  try {
    currentStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment" },
      audio: false,
    });
    video.srcObject = currentStream;
    viewfinderHint.textContent = "Center the leaf, then capture";
    scanline.hidden = false;
    captureBtn.disabled = false;
  } catch (err) {
    console.warn("Camera unavailable, falling back to upload:", err);
    viewfinderHint.textContent = "Camera unavailable — use 'Upload photo instead'";
    captureBtn.disabled = true;
  }
}
initCamera();

// ---- 2. Capture a frame from the live video ----
captureBtn.addEventListener("click", () => {
  if (!video.srcObject || !video.videoWidth || !video.videoHeight) {
    showError("Camera is not ready yet. Please allow camera permission or use 'Upload photo instead'.");
    return;
  }

  const w = video.videoWidth || 640;
  const h = video.videoHeight || 480;
  captureCanvas.width = w;
  captureCanvas.height = h;
  captureCanvas.getContext("2d").drawImage(video, 0, 0, w, h);
  captureCanvas.toBlob((blob) => {
    if (blob) sendToBackend(blob, captureCanvas.toDataURL("image/jpeg"));
  }, "image/jpeg", 0.92);
});

// ---- 3. Or let the user upload / pick a file ----
uploadBtn.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (e) => sendToBackend(file, e.target.result);
  reader.readAsDataURL(file);
});

// ---- 4. Send image to Flask backend, which calls Gemini ----
async function sendToBackend(imageBlobOrFile, dataUrlForThumb) {
  hideError();
  showLoading();

  const formData = new FormData();
  formData.append("image", imageBlobOrFile, "scan.jpg");

  try {
    const res = await fetch(`${API_BASE}/api/analyze`, {
      method: "POST",
      body: formData,
    });

    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.error || "Analysis failed");
    }

    renderResults(data, dataUrlForThumb);
  } catch (err) {
    console.error(err);
    showScan();
    showError(
      "Couldn't reach AgriVision AI. Is the backend running (python app.py) " +
      "and is your GEMINI_API_KEY set? Details: " + err.message
    );
  }
}

// ---- 5. Panel visibility helpers ----
function showLoading() {
  scanPanel.hidden = true;
  resultsPanel.hidden = true;
  loadingPanel.hidden = false;
}
function showResults() {
  loadingPanel.hidden = true;
  scanPanel.hidden = true;
  resultsPanel.hidden = false;
}
function showScan() {
  loadingPanel.hidden = true;
  resultsPanel.hidden = true;
  scanPanel.hidden = false;
}
function showError(msg) {
  errorMsg.textContent = msg;
  errorMsg.hidden = false;
}
function hideError() {
  errorMsg.hidden = true;
}

scanAgainBtn.addEventListener("click", () => {
  if (yieldChartInstance) {
    yieldChartInstance.destroy();
    yieldChartInstance = null;
  }
  showScan();
});

// ---- 6. Render the Gemini JSON response into the results panel ----
function renderResults(data, thumbDataUrl) {
  document.getElementById("scannedThumb").src = thumbDataUrl;

  const sev = (data.severity || "None").toLowerCase();
  const badge = document.getElementById("severityBadge");
  badge.textContent = `Severity: ${data.severity}`;
  badge.className = `severity-badge sev-${sev}`;

  document.getElementById("diseaseName").textContent = data.disease_detected
    ? data.disease_name || "Unknown issue detected"
    : "No disease detected — plant looks healthy";
  document.getElementById("cropName").textContent = data.crop_name || "Unknown";
  document.getElementById("confidence").textContent = `${data.confidence_percent ?? "—"}%`;
  document.getElementById("summaryText").textContent = data.summary || "";

  fillTagList("symptomsList", data.symptoms_observed);
  fillTagList("causesList", data.likely_causes, true);

  fillSteps(data.prevention_measures);

  drawYieldChart(data.yield_projection);

  showResults();
}

function fillTagList(elId, items) {
  const el = document.getElementById(elId);
  el.innerHTML = "";
  (items && items.length ? items : ["None noted"]).forEach((t) => {
    const li = document.createElement("li");
    li.textContent = t;
    el.appendChild(li);
  });
}

function fillSteps(steps) {
  const el = document.getElementById("stepsList");
  el.innerHTML = "";
  if (!steps || !steps.length) {
    el.innerHTML = "<li><span class='step-text'>No specific action needed right now — keep monitoring.</span></li>";
    return;
  }
  steps.forEach((s, i) => {
    const li = document.createElement("li");
    li.className = `priority-${(s.priority || "low").toLowerCase()}`;
    li.innerHTML = `
      <span class="step-num">${String(i + 1).padStart(2, "0")}</span>
      <span class="step-text"><strong>${escapeHtml(s.step)}</strong><span>${escapeHtml(s.detail)}</span></span>
      <span class="step-priority">${escapeHtml(s.priority || "")}</span>
    `;
    el.appendChild(li);
  });
}

function drawYieldChart(proj) {
  const ctx = document.getElementById("yieldChart").getContext("2d");
  if (yieldChartInstance) yieldChartInstance.destroy();

  const labels = proj?.week_labels || ["Now"];
  const untreated = proj?.yield_if_untreated_percent || [100];
  const treated = proj?.yield_if_treated_percent || [100];

  yieldChartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "If prevention steps are followed",
          data: treated,
          borderColor: "#245b3a",
          backgroundColor: "rgba(36, 91, 58, 0.12)",
          fill: true,
          tension: 0.35,
          pointRadius: 4,
          borderWidth: 3,
        },
        {
          label: "If left untreated",
          data: untreated,
          borderColor: "#b6472f",
          backgroundColor: "rgba(182, 71, 47, 0.08)",
          borderDash: [6, 4],
          fill: true,
          tension: 0.35,
          pointRadius: 4,
          borderWidth: 3,
        },
      ],
    },
    options: {
      responsive: true,
      plugins: {
        legend: { position: "bottom", labels: { usePointStyle: true } },
      },
      scales: {
        y: {
          min: 0,
          max: 100,
          title: { display: true, text: "Yield potential (%)" },
        },
      },
    },
  });
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str ?? "";
  return div.innerHTML;
}
