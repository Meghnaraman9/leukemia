/**
 * app.js — ALL Leukemia Detector frontend logic
 * 
 * Responsibilities:
 *   - Sidebar navigation
 *   - Drag-and-drop / file upload
 *   - POST to /predict API
 *   - Render results + confidence bars
 *   - Manage analysis history (localStorage)
 */

const API_BASE = "http://localhost:8000";  // Change to your deployed backend URL

/* ══════════════════════════════════════════════════
   State
══════════════════════════════════════════════════ */
let selectedFile  = null;
let analysisHistory = JSON.parse(localStorage.getItem("leuk_history") || "[]");

/* ══════════════════════════════════════════════════
   DOM References
══════════════════════════════════════════════════ */
const dropzone       = document.getElementById("dropzone");
const fileInput      = document.getElementById("fileInput");
const browseBtn      = document.getElementById("browseBtn");
const removeBtn      = document.getElementById("removeBtn");
const analyzeBtn     = document.getElementById("analyzeBtn");
const analyzeBtnText = document.getElementById("analyzeBtnText");
const analyzeSpinner = document.getElementById("analyzeBtnSpinner");
const previewImg     = document.getElementById("previewImg");
const dzIdle         = document.getElementById("dzIdle");
const dzPreview      = document.getElementById("dzPreview");

const resultPanel    = document.getElementById("resultPanel");
const resultEmpty    = document.getElementById("resultEmpty");
const resultContent  = document.getElementById("resultContent");
const resultBanner   = document.getElementById("resultBanner");
const resultIcon     = document.getElementById("resultIcon");
const resultLabel    = document.getElementById("resultLabel");
const resultSublabel = document.getElementById("resultSublabel");
const confALL        = document.getElementById("confALL");
const confNormal     = document.getElementById("confNormal");
const barALL         = document.getElementById("barALL");
const barNormal      = document.getElementById("barNormal");
const metaConf       = document.getElementById("metaConf");
const metaTime       = document.getElementById("metaTime");
const recommendation = document.getElementById("recommendation");

const apiStatus   = document.getElementById("apiStatus");
const historyList = document.getElementById("historyList");
const historyEmpty = document.getElementById("historyEmpty");
const clearHistBtn = document.getElementById("clearHistBtn");

/* ══════════════════════════════════════════════════
   Navigation
══════════════════════════════════════════════════ */
document.querySelectorAll(".nav-item").forEach(link => {
  link.addEventListener("click", e => {
    e.preventDefault();
    const page = link.dataset.page;

    document.querySelectorAll(".nav-item").forEach(l => l.classList.remove("active"));
    document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));

    link.classList.add("active");
    document.getElementById(`page-${page}`).classList.add("active");

    if (page === "history") renderHistory();
  });
});

/* ══════════════════════════════════════════════════
   API Health Check
══════════════════════════════════════════════════ */
async function checkApiHealth() {
  const dot   = apiStatus.querySelector(".dot");
  const label = apiStatus.childNodes[1];
  try {
    const res = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(3000) });
    if (res.ok) {
      dot.className = "dot online";
      apiStatus.lastChild.textContent = " API Online";
    } else throw new Error();
  } catch {
    dot.className = "dot offline";
    apiStatus.lastChild.textContent = " API Offline";
  }
}
// Fix text node properly
apiStatus.innerHTML = `<span class="dot"></span> Connecting…`;
checkApiHealth();
setInterval(checkApiHealth, 30000);

/* ══════════════════════════════════════════════════
   File handling
══════════════════════════════════════════════════ */
browseBtn.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", e => handleFile(e.target.files[0]));

// Drag & drop
dropzone.addEventListener("dragover",  e => { e.preventDefault(); dropzone.classList.add("drag-over"); });
dropzone.addEventListener("dragleave", ()  => dropzone.classList.remove("drag-over"));
dropzone.addEventListener("drop", e => {
  e.preventDefault();
  dropzone.classList.remove("drag-over");
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

dropzone.addEventListener("click", e => {
  if (selectedFile) return;
  if (e.target === removeBtn || removeBtn.contains(e.target)) return;
  fileInput.click();
});

removeBtn.addEventListener("click", e => {
  e.stopPropagation();
  clearFile();
});

function handleFile(file) {
  if (!file) return;
  if (!["image/jpeg", "image/jpg", "image/png"].includes(file.type)) {
    alert("Please upload a JPEG or PNG image.");
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    alert("File too large. Max 10 MB.");
    return;
  }

  selectedFile = file;
  const reader = new FileReader();
  reader.onload = ev => {
    previewImg.src = ev.target.result;
    dzIdle.classList.add("hidden");
    dzPreview.classList.remove("hidden");
    dropzone.classList.add("has-file");
    analyzeBtn.disabled = false;
    resetResult();
  };
  reader.readAsDataURL(file);
}

function clearFile() {
  selectedFile = null;
  fileInput.value = "";
  previewImg.src = "";
  dzPreview.classList.add("hidden");
  dzIdle.classList.remove("hidden");
  dropzone.classList.remove("has-file");
  analyzeBtn.disabled = true;
  resetResult();
}

/* ══════════════════════════════════════════════════
   Prediction
══════════════════════════════════════════════════ */
analyzeBtn.addEventListener("click", runPrediction);

async function runPrediction() {
  if (!selectedFile) return;

  // Loading state
  analyzeBtn.disabled = true;
  analyzeBtnText.textContent = "Analyzing…";
  analyzeSpinner.classList.remove("hidden");
  resetResult();

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const res = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Unknown error" }));
      throw new Error(err.detail || `Server error ${res.status}`);
    }

    const data = await res.json();
    renderResult(data);
    addToHistory(data);

  } catch (err) {
    showError(err.message);
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtnText.textContent = "Analyze Image";
    analyzeSpinner.classList.add("hidden");
  }
}

/* ══════════════════════════════════════════════════
   Render Result
══════════════════════════════════════════════════ */
function renderResult(data) {
  const isALL    = data.label === "ALL";
  const confPct  = (data.confidence * 100).toFixed(1) + "%";
  const allPct   = (data.class_probabilities.ALL    * 100).toFixed(1) + "%";
  const normPct  = (data.class_probabilities.Normal * 100).toFixed(1) + "%";

  // Banner
  resultBanner.className = "result-banner " + (isALL ? "all" : "normal");
  resultIcon.textContent     = isALL ? "⚠️" : "✅";
  resultLabel.textContent    = isALL ? "ALL Detected" : "Normal Cell";
  resultSublabel.textContent = isALL
    ? "Lymphoblast (blast cell) characteristics detected"
    : "Mature lymphocyte — no blast features detected";

  // Confidence bars (animate next frame)
  confALL.textContent    = allPct;
  confNormal.textContent = normPct;
  requestAnimationFrame(() => {
    barALL.style.width    = allPct;
    barNormal.style.width = normPct;
  });

  // Meta
  metaConf.textContent = confPct;
  metaTime.textContent = data.inference_time_ms.toFixed(0) + " ms";

  // Recommendation
  recommendation.className = "recommendation " + (isALL ? "all" : "normal");
  recommendation.innerHTML = isALL
    ? `<strong>⚠️ Consult a hematologist immediately.</strong> Blast cells detected with ${confPct} confidence. This is a screening tool — formal bone marrow biopsy and clinical evaluation required for diagnosis.`
    : `<strong>✅ No blast features detected</strong> with ${confPct} confidence. Routine follow-up as advised by your clinician. Always correlate with CBC and clinical context.`;

  // Show
  resultEmpty.classList.add("hidden");
  resultContent.classList.remove("hidden");
}

function resetResult() {
  resultEmpty.classList.remove("hidden");
  resultContent.classList.add("hidden");
  barALL.style.width    = "0%";
  barNormal.style.width = "0%";
}

function showError(msg) {
  resultEmpty.classList.remove("hidden");
  resultContent.classList.add("hidden");
  resultEmpty.innerHTML = `<span style="color:#fc8181;font-size:1.8rem">✕</span><p style="color:#fc8181">${msg}</p>`;
}

/* ══════════════════════════════════════════════════
   History
══════════════════════════════════════════════════ */
function addToHistory(data) {
  const entry = {
    id:        Date.now(),
    filename:  selectedFile.name,
    label:     data.label,
    confidence: data.confidence,
    time_ms:   data.inference_time_ms,
    probs:     data.class_probabilities,
    thumb:     previewImg.src,
    timestamp: new Date().toLocaleString(),
  };
  analysisHistory.unshift(entry);
  if (analysisHistory.length > 50) analysisHistory.pop();
  localStorage.setItem("leuk_history", JSON.stringify(analysisHistory));
}

function renderHistory() {
  historyList.innerHTML = "";

  if (analysisHistory.length === 0) {
    historyList.innerHTML = `<div class="history-empty">No analyses yet. Run your first detection!</div>`;
    return;
  }

  analysisHistory.forEach(entry => {
    const isALL = entry.label === "ALL";
    const div = document.createElement("div");
    div.className = "history-item";
    div.innerHTML = `
      <img class="history-thumb" src="${entry.thumb}" alt="${entry.filename}">
      <div class="history-info">
        <div class="history-filename">${entry.filename}</div>
        <div class="history-meta">${entry.timestamp} &nbsp;·&nbsp; ${entry.time_ms.toFixed(0)} ms</div>
      </div>
      <span class="label-pill ${isALL ? "all" : "normal"}">${entry.label} — ${(entry.confidence*100).toFixed(1)}%</span>
    `;
    historyList.appendChild(div);
  });
}

clearHistBtn.addEventListener("click", () => {
  if (!confirm("Clear all history?")) return;
  analysisHistory = [];
  localStorage.removeItem("leuk_history");
  renderHistory();
});