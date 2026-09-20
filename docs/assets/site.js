"use strict";

const SIZE = 256;
const PIXELS = SIZE * SIZE;
const MODEL_URL = "assets/model/multiorgan_unet.onnx";
const ORGANS = [
  { id: 1, name: "Lungs", color: [38, 140, 255] },
  { id: 2, name: "Heart", color: [255, 51, 51] },
  { id: 3, name: "Liver", color: [255, 153, 25] },
  { id: 4, name: "Kidneys", color: [38, 217, 89] },
  { id: 5, name: "Spleen", color: [166, 64, 230] }
];

const elements = {
  modelState: document.querySelector("#model-state"),
  caseSelect: document.querySelector("#case-select"),
  loadCase: document.querySelector("#load-case"),
  uploadInput: document.querySelector("#upload-input"),
  inputCanvas: document.querySelector("#input-canvas"),
  inputCaption: document.querySelector("#input-caption"),
  predictButton: document.querySelector("#predict-button"),
  status: document.querySelector("#status-message"),
  predictionCanvas: document.querySelector("#prediction-canvas"),
  maskCanvas: document.querySelector("#mask-canvas"),
  referenceCanvas: document.querySelector("#reference-canvas"),
  opacity: document.querySelector("#opacity"),
  opacityValue: document.querySelector("#opacity-value"),
  organChecks: [...document.querySelectorAll('input[name="organ"]')],
  inferenceTime: document.querySelector("#inference-time"),
  confidence: document.querySelector("#confidence"),
  downloadMask: document.querySelector("#download-mask"),
  metricsNote: document.querySelector("#metrics-note"),
  metricsTable: document.querySelector("#metrics-table"),
  metricsBody: document.querySelector("#metrics-table tbody"),
  meanDice: document.querySelector("#mean-dice"),
  meanIou: document.querySelector("#mean-iou"),
  editOrgan: document.querySelector("#edit-organ"),
  editTools: [...document.querySelectorAll('input[name="edit-tool"]')],
  brushSize: document.querySelector("#brush-size"),
  brushValue: document.querySelector("#brush-value"),
  correctionCanvas: document.querySelector("#correction-canvas"),
  applyCorrection: document.querySelector("#apply-correction"),
  discardEdits: document.querySelector("#discard-edits"),
  resetPrediction: document.querySelector("#reset-prediction")
};

let session = null;
let inputPixels = null;
let referenceLabels = null;
let predictedLabels = null;
let originalLabels = null;
let editLabels = null;
let currentCase = "s0212_z0287";
let drawing = false;
let lastPoint = null;
let corrected = false;

function setStatus(message, kind = "") {
  elements.status.textContent = message;
  elements.status.className = `status-message ${kind}`.trim();
}

function imageFromUrl(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error(`Could not load ${url}`));
    image.src = url;
  });
}

function writeGrayscale(canvas, values) {
  const context = canvas.getContext("2d");
  const output = context.createImageData(SIZE, SIZE);
  for (let index = 0; index < PIXELS; index += 1) {
    const value = values[index];
    const offset = index * 4;
    output.data[offset] = value;
    output.data[offset + 1] = value;
    output.data[offset + 2] = value;
    output.data[offset + 3] = 255;
  }
  context.putImageData(output, 0, 0);
}

function prepareInputImage(image) {
  const context = elements.inputCanvas.getContext("2d", { willReadFrequently: true });
  context.clearRect(0, 0, SIZE, SIZE);
  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = "high";
  context.drawImage(image, 0, 0, SIZE, SIZE);
  const source = context.getImageData(0, 0, SIZE, SIZE).data;
  inputPixels = new Uint8Array(PIXELS);
  for (let index = 0; index < PIXELS; index += 1) {
    const offset = index * 4;
    inputPixels[index] = Math.round(
      0.299 * source[offset] + 0.587 * source[offset + 1] + 0.114 * source[offset + 2]
    );
  }
  writeGrayscale(elements.inputCanvas, inputPixels);
}

async function loadReference(url) {
  const image = await imageFromUrl(url);
  const canvas = document.createElement("canvas");
  canvas.width = SIZE;
  canvas.height = SIZE;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.imageSmoothingEnabled = false;
  context.drawImage(image, 0, 0, SIZE, SIZE);
  const pixels = context.getImageData(0, 0, SIZE, SIZE).data;
  const labels = new Uint8Array(PIXELS);
  for (let index = 0; index < PIXELS; index += 1) labels[index] = pixels[index * 4];
  return labels;
}

function clearPrediction() {
  predictedLabels = null;
  originalLabels = null;
  editLabels = null;
  corrected = false;
  elements.inferenceTime.textContent = "–";
  elements.confidence.textContent = "–";
  elements.downloadMask.disabled = true;
  elements.applyCorrection.disabled = true;
  elements.discardEdits.disabled = true;
  elements.resetPrediction.disabled = true;
  elements.metricsTable.hidden = true;
  elements.metricsNote.hidden = false;
  elements.metricsNote.textContent = "Run a prediction to calculate measurements.";
  if (inputPixels) {
    renderBase(elements.predictionCanvas);
    renderBase(elements.referenceCanvas, referenceLabels ? referenceLabels : null);
    renderBase(elements.correctionCanvas);
  }
  elements.maskCanvas.getContext("2d").clearRect(0, 0, SIZE, SIZE);
}

async function loadPreparedCase() {
  const caseId = elements.caseSelect.value;
  setStatus(`Loading prepared slice ${caseId.replace("_", " ")}…`);
  try {
    const [image, labels] = await Promise.all([
      imageFromUrl(`assets/cases/images/${caseId}.png`),
      loadReference(`assets/cases/masks/${caseId}.png`)
    ]);
    prepareInputImage(image);
    referenceLabels = labels;
    currentCase = caseId;
    elements.inputCaption.textContent = `Prepared slice ${caseId.replace("_", " ")}`;
    elements.uploadInput.value = "";
    clearPrediction();
    renderReference();
    setStatus(session ? "Prepared slice loaded. Press Predict five organs." : "Prepared slice loaded. Waiting for the model…");
    elements.predictButton.disabled = !session;
  } catch (error) {
    setStatus(error.message, "error");
  }
}

async function loadUploadedFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    setStatus("Choose a PNG or JPEG image.", "error");
    return;
  }
  const objectUrl = URL.createObjectURL(file);
  try {
    const image = await imageFromUrl(objectUrl);
    prepareInputImage(image);
    referenceLabels = null;
    currentCase = file.name.replace(/\.[^.]+$/, "").replace(/[^a-zA-Z0-9_-]/g, "_") || "uploaded";
    elements.inputCaption.textContent = `Uploaded image ${file.name}`;
    clearPrediction();
    renderReference();
    setStatus(session ? "Uploaded image ready. Press Predict five organs." : "Uploaded image ready. Waiting for the model…");
    elements.predictButton.disabled = !session;
  } catch (error) {
    setStatus(`Could not read the selected image: ${error.message}`, "error");
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

async function initializeModel() {
  try {
    ort.env.wasm.wasmPaths = new URL("assets/runtime/", window.location.href).href;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all"
    });
    elements.modelState.className = "model-state ready";
    elements.modelState.innerHTML = "<span></span>Model ready";
    elements.predictButton.disabled = !inputPixels;
    if (inputPixels) setStatus("Model and image are ready. Press Predict five organs.");
  } catch (error) {
    console.error(error);
    elements.modelState.className = "model-state error";
    elements.modelState.innerHTML = "<span></span>Model error";
    setStatus(`The browser model could not be loaded: ${error.message}`, "error");
  }
}

function visibleClasses() {
  return new Set(elements.organChecks.filter((input) => input.checked).map((input) => Number(input.value)));
}

function renderBase(canvas, labels = null) {
  if (!inputPixels) return;
  const context = canvas.getContext("2d");
  const output = context.createImageData(SIZE, SIZE);
  const visible = visibleClasses();
  const opacity = Number(elements.opacity.value) / 100;
  for (let index = 0; index < PIXELS; index += 1) {
    const gray = inputPixels[index];
    const classId = labels ? labels[index] : 0;
    const color = classId && visible.has(classId) ? ORGANS[classId - 1].color : null;
    const offset = index * 4;
    output.data[offset] = color ? Math.round(gray * (1 - opacity) + color[0] * opacity) : gray;
    output.data[offset + 1] = color ? Math.round(gray * (1 - opacity) + color[1] * opacity) : gray;
    output.data[offset + 2] = color ? Math.round(gray * (1 - opacity) + color[2] * opacity) : gray;
    output.data[offset + 3] = 255;
  }
  context.putImageData(output, 0, 0);
}

function renderMask() {
  const context = elements.maskCanvas.getContext("2d");
  const output = context.createImageData(SIZE, SIZE);
  const visible = visibleClasses();
  for (let index = 0; index < PIXELS; index += 1) {
    const classId = predictedLabels ? predictedLabels[index] : 0;
    const color = classId && visible.has(classId) ? ORGANS[classId - 1].color : [0, 0, 0];
    const offset = index * 4;
    output.data[offset] = color[0]; output.data[offset + 1] = color[1]; output.data[offset + 2] = color[2]; output.data[offset + 3] = 255;
  }
  context.putImageData(output, 0, 0);
}

function renderReference() {
  if (referenceLabels) {
    renderBase(elements.referenceCanvas, referenceLabels);
    return;
  }
  const context = elements.referenceCanvas.getContext("2d");
  context.fillStyle = "#07121b";
  context.fillRect(0, 0, SIZE, SIZE);
  context.fillStyle = "#9fb0bc";
  context.font = "13px system-ui";
  context.textAlign = "center";
  context.fillText("No reference mask", SIZE / 2, SIZE / 2);
}

function renderCorrection() {
  if (!inputPixels) return;
  const context = elements.correctionCanvas.getContext("2d");
  const output = context.createImageData(SIZE, SIZE);
  const selected = Number(elements.editOrgan.value);
  const color = ORGANS[selected - 1].color;
  for (let index = 0; index < PIXELS; index += 1) {
    const gray = inputPixels[index];
    const active = editLabels && editLabels[index] === selected;
    const offset = index * 4;
    output.data[offset] = active ? Math.round(gray * 0.45 + color[0] * 0.55) : gray;
    output.data[offset + 1] = active ? Math.round(gray * 0.45 + color[1] * 0.55) : gray;
    output.data[offset + 2] = active ? Math.round(gray * 0.45 + color[2] * 0.55) : gray;
    output.data[offset + 3] = 255;
  }
  context.putImageData(output, 0, 0);
}

function renderAll() {
  renderBase(elements.predictionCanvas, predictedLabels);
  renderMask();
  renderReference();
  renderCorrection();
}

function updateMetrics() {
  if (!predictedLabels) return;
  if (!referenceLabels) {
    elements.metricsTable.hidden = true;
    elements.metricsNote.hidden = false;
    elements.metricsNote.textContent = "No reference mask is available for an uploaded image.";
    return;
  }
  elements.metricsBody.replaceChildren();
  const presentDice = [];
  const presentIou = [];
  for (const organ of ORGANS) {
    let predicted = 0, expected = 0, intersection = 0, union = 0;
    for (let index = 0; index < PIXELS; index += 1) {
      const isPredicted = predictedLabels[index] === organ.id;
      const isExpected = referenceLabels[index] === organ.id;
      if (isPredicted) predicted += 1;
      if (isExpected) expected += 1;
      if (isPredicted && isExpected) intersection += 1;
      if (isPredicted || isExpected) union += 1;
    }
    const denominator = predicted + expected;
    const dice = denominator ? (2 * intersection) / denominator : null;
    const iou = union ? intersection / union : null;
    if (expected > 0 && dice !== null && iou !== null) {
      presentDice.push(dice);
      presentIou.push(iou);
    }
    const row = document.createElement("tr");
    row.innerHTML = `<td><i class="dot" style="background:rgb(${organ.color.join(",")})"></i> ${organ.name}</td><td>${dice === null ? "–" : dice.toFixed(3)}</td><td>${iou === null ? "–" : iou.toFixed(3)}</td><td>${expected.toLocaleString()}</td>`;
    elements.metricsBody.append(row);
  }
  const average = (values) => values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
  const meanDice = average(presentDice);
  const meanIou = average(presentIou);
  elements.meanDice.textContent = meanDice === null ? "–" : meanDice.toFixed(3);
  elements.meanIou.textContent = meanIou === null ? "–" : meanIou.toFixed(3);
  elements.metricsNote.hidden = true;
  elements.metricsTable.hidden = false;
}

async function predict() {
  if (!session || !inputPixels) return;
  elements.predictButton.disabled = true;
  elements.predictButton.textContent = "Predicting…";
  setStatus("Running the U-Net in this browser…");
  await new Promise((resolve) => requestAnimationFrame(resolve));
  try {
    const input = new Float32Array(PIXELS);
    for (let index = 0; index < PIXELS; index += 1) input[index] = inputPixels[index] / 127.5 - 1;
    const tensor = new ort.Tensor("float32", input, [1, 1, SIZE, SIZE]);
    const started = performance.now();
    const outputMap = await session.run({ input: tensor });
    const elapsed = performance.now() - started;
    const logits = outputMap.logits.data;
    const labels = new Uint8Array(PIXELS);
    let confidenceSum = 0;
    let foregroundCount = 0;
    for (let index = 0; index < PIXELS; index += 1) {
      let bestClass = 0;
      let bestLogit = logits[index];
      for (let classId = 1; classId < 6; classId += 1) {
        const value = logits[classId * PIXELS + index];
        if (value > bestLogit) { bestLogit = value; bestClass = classId; }
      }
      labels[index] = bestClass;
      if (bestClass > 0) {
        let denominator = 0;
        for (let classId = 0; classId < 6; classId += 1) denominator += Math.exp(logits[classId * PIXELS + index] - bestLogit);
        confidenceSum += 1 / denominator;
        foregroundCount += 1;
      }
    }
    predictedLabels = labels;
    originalLabels = labels.slice();
    editLabels = labels.slice();
    corrected = false;
    elements.inferenceTime.textContent = elapsed < 1000 ? `${Math.round(elapsed)} ms` : `${(elapsed / 1000).toFixed(2)} s`;
    elements.confidence.textContent = foregroundCount ? (confidenceSum / foregroundCount).toFixed(3) : "–";
    elements.downloadMask.disabled = false;
    elements.applyCorrection.disabled = false;
    elements.discardEdits.disabled = false;
    elements.resetPrediction.disabled = false;
    renderAll();
    updateMetrics();
    setStatus("Prediction complete. Inspect, download, or correct the mask.", "success");
  } catch (error) {
    console.error(error);
    setStatus(`Prediction failed: ${error.message}`, "error");
  } finally {
    elements.predictButton.disabled = false;
    elements.predictButton.textContent = "Predict five organs";
  }
}

function downloadMask() {
  if (!predictedLabels) return;
  const canvas = document.createElement("canvas");
  canvas.width = SIZE; canvas.height = SIZE;
  const context = canvas.getContext("2d");
  const output = context.createImageData(SIZE, SIZE);
  for (let index = 0; index < PIXELS; index += 1) {
    const value = predictedLabels[index];
    const offset = index * 4;
    output.data[offset] = value; output.data[offset + 1] = value; output.data[offset + 2] = value; output.data[offset + 3] = 255;
  }
  context.putImageData(output, 0, 0);
  canvas.toBlob((blob) => {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `${currentCase}${corrected ? "_corrected" : ""}_labels.png`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }, "image/png");
}

function canvasPoint(event) {
  const bounds = elements.correctionCanvas.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(SIZE - 1, (event.clientX - bounds.left) * SIZE / bounds.width)),
    y: Math.max(0, Math.min(SIZE - 1, (event.clientY - bounds.top) * SIZE / bounds.height))
  };
}

function applyBrush(point) {
  if (!editLabels) return;
  const classId = Number(elements.editOrgan.value);
  const tool = elements.editTools.find((input) => input.checked).value;
  const radius = Number(elements.brushSize.value) / 2;
  const left = Math.max(0, Math.floor(point.x - radius));
  const right = Math.min(SIZE - 1, Math.ceil(point.x + radius));
  const top = Math.max(0, Math.floor(point.y - radius));
  const bottom = Math.min(SIZE - 1, Math.ceil(point.y + radius));
  for (let y = top; y <= bottom; y += 1) {
    for (let x = left; x <= right; x += 1) {
      if ((x - point.x) ** 2 + (y - point.y) ** 2 > radius ** 2) continue;
      const index = y * SIZE + x;
      if (tool === "draw") editLabels[index] = classId;
      else if (editLabels[index] === classId) editLabels[index] = 0;
    }
  }
}

function drawTo(point) {
  if (!lastPoint) {
    applyBrush(point);
  } else {
    const distance = Math.hypot(point.x - lastPoint.x, point.y - lastPoint.y);
    const steps = Math.max(1, Math.ceil(distance / Math.max(1, Number(elements.brushSize.value) / 4)));
    for (let step = 1; step <= steps; step += 1) {
      applyBrush({ x: lastPoint.x + (point.x - lastPoint.x) * step / steps, y: lastPoint.y + (point.y - lastPoint.y) * step / steps });
    }
  }
  lastPoint = point;
  renderCorrection();
}

function applyCorrection() {
  if (!editLabels) return;
  predictedLabels = editLabels.slice();
  corrected = true;
  renderAll();
  updateMetrics();
  setStatus(`${ORGANS[Number(elements.editOrgan.value) - 1].name} correction applied.`, "success");
}

function discardEdits() {
  if (!predictedLabels) return;
  editLabels = predictedLabels.slice();
  renderCorrection();
  setStatus("Unapplied editor changes discarded.");
}

function restorePrediction() {
  if (!originalLabels) return;
  predictedLabels = originalLabels.slice();
  editLabels = originalLabels.slice();
  corrected = false;
  renderAll();
  updateMetrics();
  setStatus("Original model prediction restored.");
}

elements.loadCase.addEventListener("click", loadPreparedCase);
elements.uploadInput.addEventListener("change", () => loadUploadedFile(elements.uploadInput.files[0]));
elements.predictButton.addEventListener("click", predict);
elements.opacity.addEventListener("input", () => { elements.opacityValue.textContent = `${elements.opacity.value}%`; if (inputPixels) renderAll(); });
elements.organChecks.forEach((input) => input.addEventListener("change", () => { if (inputPixels) renderAll(); }));
elements.downloadMask.addEventListener("click", downloadMask);
elements.editOrgan.addEventListener("change", discardEdits);
elements.brushSize.addEventListener("input", () => { elements.brushValue.textContent = `${elements.brushSize.value} px`; });
elements.applyCorrection.addEventListener("click", applyCorrection);
elements.discardEdits.addEventListener("click", discardEdits);
elements.resetPrediction.addEventListener("click", restorePrediction);
elements.correctionCanvas.addEventListener("pointerdown", (event) => {
  if (!editLabels) return;
  drawing = true; lastPoint = null;
  elements.correctionCanvas.setPointerCapture(event.pointerId);
  drawTo(canvasPoint(event));
});
elements.correctionCanvas.addEventListener("pointermove", (event) => { if (drawing) drawTo(canvasPoint(event)); });
elements.correctionCanvas.addEventListener("pointerup", () => { drawing = false; lastPoint = null; });
elements.correctionCanvas.addEventListener("pointercancel", () => { drawing = false; lastPoint = null; });

Promise.all([initializeModel(), loadPreparedCase()]).catch((error) => setStatus(error.message, "error"));
