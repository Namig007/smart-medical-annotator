"use strict";

const LABEL_COLORS = [
  [0, 0, 0],
  [255, 65, 65],
  [53, 211, 108],
  [47, 141, 255],
  [255, 212, 59],
  [166, 75, 229]
];

const elements = {
  file: document.querySelector("#mri-file"),
  volumeName: document.querySelector("#volume-name"),
  dimensions: document.querySelector("#volume-dimensions"),
  voxelSize: document.querySelector("#voxel-size"),
  annotatedCount: document.querySelector("#annotated-count"),
  viewControls: document.querySelector("#view-controls"),
  drawControls: document.querySelector("#draw-controls"),
  planeButtons: [...document.querySelectorAll("[data-plane]")],
  sliceSlider: document.querySelector("#slice-slider"),
  sliceValue: document.querySelector("#slice-value"),
  label: document.querySelector("#annotation-label"),
  tools: [...document.querySelectorAll('input[name="mri-tool"]')],
  brushSize: document.querySelector("#mri-brush-size"),
  brushValue: document.querySelector("#mri-brush-value"),
  opacity: document.querySelector("#mri-opacity"),
  opacityValue: document.querySelector("#mri-opacity-value"),
  undo: document.querySelector("#undo-stroke"),
  clearSlice: document.querySelector("#clear-slice"),
  clearVolume: document.querySelector("#clear-volume"),
  exportMask: document.querySelector("#export-mask"),
  canvas: document.querySelector("#mri-canvas"),
  emptyViewer: document.querySelector("#empty-viewer"),
  viewerTitle: document.querySelector("#viewer-title"),
  viewerDescription: document.querySelector("#viewer-description"),
  status: document.querySelector("#mri-status")
};

let volume = null;
let currentPlane = "axial";
let currentSlice = 0;
let annotatedVoxels = 0;
let undoStack = [];
let activeStroke = null;
let drawing = false;
let previousPoint = null;
let renderPending = false;

function setStatus(message, kind = "") {
  elements.status.textContent = message;
  elements.status.className = `status-message ${kind}`.trim();
}

function formatNumber(value) {
  if (!Number.isFinite(value)) return "-";
  return value >= 10 ? value.toFixed(1) : value.toFixed(2);
}

function createVoxelReader(imageBuffer, datatypeCode, littleEndian, slope, intercept) {
  const view = new DataView(imageBuffer);
  let bytesPerVoxel;
  let readRaw;

  switch (datatypeCode) {
    case 2:
      bytesPerVoxel = 1;
      readRaw = (offset) => view.getUint8(offset);
      break;
    case 4:
      bytesPerVoxel = 2;
      readRaw = (offset) => view.getInt16(offset, littleEndian);
      break;
    case 8:
      bytesPerVoxel = 4;
      readRaw = (offset) => view.getInt32(offset, littleEndian);
      break;
    case 16:
      bytesPerVoxel = 4;
      readRaw = (offset) => view.getFloat32(offset, littleEndian);
      break;
    case 64:
      bytesPerVoxel = 8;
      readRaw = (offset) => view.getFloat64(offset, littleEndian);
      break;
    case 256:
      bytesPerVoxel = 1;
      readRaw = (offset) => view.getInt8(offset);
      break;
    case 512:
      bytesPerVoxel = 2;
      readRaw = (offset) => view.getUint16(offset, littleEndian);
      break;
    case 768:
      bytesPerVoxel = 4;
      readRaw = (offset) => view.getUint32(offset, littleEndian);
      break;
    default:
      throw new Error(`Unsupported NIfTI datatype code: ${datatypeCode}`);
  }

  return (index) => readRaw(index * bytesPerVoxel) * slope + intercept;
}

function calculateWindow(readValue, voxelCount) {
  const sampleLimit = 100000;
  const step = Math.max(1, Math.floor(voxelCount / sampleLimit));
  const values = [];
  for (let index = 0; index < voxelCount; index += step) {
    const value = readValue(index);
    if (Number.isFinite(value)) values.push(value);
  }
  if (!values.length) return { low: 0, high: 1 };
  values.sort((a, b) => a - b);
  let low = values[Math.floor((values.length - 1) * 0.01)];
  let high = values[Math.floor((values.length - 1) * 0.99)];
  if (!(high > low)) {
    low = values[0];
    high = values[values.length - 1];
  }
  if (!(high > low)) high = low + 1;
  return { low, high };
}

function planeGeometry(plane = currentPlane) {
  if (!volume) return { width: 1, height: 1, maximum: 0 };
  const [width, height, depth] = volume.dimensions;
  if (plane === "coronal") return { width, height: depth, maximum: height - 1 };
  if (plane === "sagittal") return { width: height, height: depth, maximum: width - 1 };
  return { width, height, maximum: depth - 1 };
}

function voxelIndex(x, y, plane = currentPlane, slice = currentSlice) {
  const [width, height] = volume.dimensions;
  if (plane === "coronal") return x + width * (slice + height * y);
  if (plane === "sagittal") return slice + width * (x + height * y);
  return x + width * (y + height * slice);
}

function scheduleRender() {
  if (renderPending) return;
  renderPending = true;
  requestAnimationFrame(() => {
    renderPending = false;
    renderSlice();
  });
}

function renderSlice() {
  if (!volume) return;
  const geometry = planeGeometry();
  if (elements.canvas.width !== geometry.width || elements.canvas.height !== geometry.height) {
    elements.canvas.width = geometry.width;
    elements.canvas.height = geometry.height;
  }
  const context = elements.canvas.getContext("2d");
  const output = context.createImageData(geometry.width, geometry.height);
  const opacity = Number(elements.opacity.value) / 100;
  const windowWidth = volume.window.high - volume.window.low;

  for (let y = 0; y < geometry.height; y += 1) {
    for (let x = 0; x < geometry.width; x += 1) {
      const sourceIndex = voxelIndex(x, y);
      const value = volume.readValue(sourceIndex);
      const normalized = Number.isFinite(value)
        ? Math.max(0, Math.min(1, (value - volume.window.low) / windowWidth))
        : 0;
      const gray = Math.round(normalized * 255);
      const label = volume.mask[sourceIndex];
      const color = LABEL_COLORS[label] || LABEL_COLORS[0];
      const outputIndex = (x + geometry.width * y) * 4;
      output.data[outputIndex] = label ? Math.round(gray * (1 - opacity) + color[0] * opacity) : gray;
      output.data[outputIndex + 1] = label ? Math.round(gray * (1 - opacity) + color[1] * opacity) : gray;
      output.data[outputIndex + 2] = label ? Math.round(gray * (1 - opacity) + color[2] * opacity) : gray;
      output.data[outputIndex + 3] = 255;
    }
  }
  context.putImageData(output, 0, 0);
  elements.viewerTitle.textContent = `${currentPlane[0].toUpperCase()}${currentPlane.slice(1)} view`;
  elements.viewerDescription.textContent = `Slice ${currentSlice + 1} of ${geometry.maximum + 1}`;
  elements.sliceValue.textContent = `${currentSlice + 1} / ${geometry.maximum + 1}`;
}

function updateAnnotatedCount() {
  elements.annotatedCount.textContent = `${annotatedVoxels.toLocaleString()} voxels`;
}

function setPlane(plane) {
  if (!volume) return;
  volume.slicePositions[currentPlane] = currentSlice;
  currentPlane = plane;
  const geometry = planeGeometry();
  currentSlice = Math.max(0, Math.min(geometry.maximum, volume.slicePositions[plane]));
  elements.sliceSlider.max = String(geometry.maximum);
  elements.sliceSlider.value = String(currentSlice);
  elements.planeButtons.forEach((button) => button.classList.toggle("active", button.dataset.plane === plane));
  renderSlice();
}

function currentTool() {
  return elements.tools.find((input) => input.checked).value;
}

function pointFromEvent(event) {
  const bounds = elements.canvas.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(elements.canvas.width - 1, (event.clientX - bounds.left) * elements.canvas.width / bounds.width)),
    y: Math.max(0, Math.min(elements.canvas.height - 1, (event.clientY - bounds.top) * elements.canvas.height / bounds.height))
  };
}

function changeVoxel(index, newValue) {
  const oldValue = volume.mask[index];
  if (oldValue === newValue) return;
  if (!activeStroke.has(index)) activeStroke.set(index, oldValue);
  volume.mask[index] = newValue;
  if (oldValue === 0 && newValue !== 0) annotatedVoxels += 1;
  else if (oldValue !== 0 && newValue === 0) annotatedVoxels -= 1;
}

function applyBrush(point) {
  if (!volume || !activeStroke) return;
  const geometry = planeGeometry();
  const radius = Number(elements.brushSize.value) / 2;
  const selectedLabel = Number(elements.label.value);
  const newValue = currentTool() === "erase" ? 0 : selectedLabel;
  const left = Math.max(0, Math.floor(point.x - radius));
  const right = Math.min(geometry.width - 1, Math.ceil(point.x + radius));
  const top = Math.max(0, Math.floor(point.y - radius));
  const bottom = Math.min(geometry.height - 1, Math.ceil(point.y + radius));

  for (let y = top; y <= bottom; y += 1) {
    for (let x = left; x <= right; x += 1) {
      if ((x - point.x) ** 2 + (y - point.y) ** 2 <= radius ** 2) {
        changeVoxel(voxelIndex(x, y), newValue);
      }
    }
  }
}

function drawTo(point) {
  if (!previousPoint) {
    applyBrush(point);
  } else {
    const distance = Math.hypot(point.x - previousPoint.x, point.y - previousPoint.y);
    const stepLength = Math.max(1, Number(elements.brushSize.value) / 4);
    const steps = Math.max(1, Math.ceil(distance / stepLength));
    for (let step = 1; step <= steps; step += 1) {
      applyBrush({
        x: previousPoint.x + (point.x - previousPoint.x) * step / steps,
        y: previousPoint.y + (point.y - previousPoint.y) * step / steps
      });
    }
  }
  previousPoint = point;
  updateAnnotatedCount();
  scheduleRender();
}

function finishStroke() {
  if (activeStroke && activeStroke.size) {
    undoStack.push([...activeStroke.entries()]);
    if (undoStack.length > 30) undoStack.shift();
    elements.undo.disabled = false;
  }
  activeStroke = null;
  previousPoint = null;
  drawing = false;
}

function undoLastStroke() {
  if (!volume || !undoStack.length) return;
  const changes = undoStack.pop();
  for (const [index, previousValue] of changes) {
    const currentValue = volume.mask[index];
    volume.mask[index] = previousValue;
    if (currentValue === 0 && previousValue !== 0) annotatedVoxels += 1;
    else if (currentValue !== 0 && previousValue === 0) annotatedVoxels -= 1;
  }
  elements.undo.disabled = undoStack.length === 0;
  updateAnnotatedCount();
  renderSlice();
  setStatus("Last annotation action undone.");
}

function clearCurrentSlice() {
  if (!volume) return;
  const geometry = planeGeometry();
  activeStroke = new Map();
  for (let y = 0; y < geometry.height; y += 1) {
    for (let x = 0; x < geometry.width; x += 1) changeVoxel(voxelIndex(x, y), 0);
  }
  finishStroke();
  updateAnnotatedCount();
  renderSlice();
  setStatus(`${currentPlane[0].toUpperCase()}${currentPlane.slice(1)} slice ${currentSlice + 1} cleared.`);
}

function clearWholeVolume() {
  if (!volume || annotatedVoxels === 0) return;
  if (!window.confirm("Clear every annotation in this volume?")) return;
  volume.mask.fill(0);
  annotatedVoxels = 0;
  undoStack = [];
  elements.undo.disabled = true;
  updateAnnotatedCount();
  renderSlice();
  setStatus("All volume annotations cleared.");
}

function updateNiftiHeader(output, version, offset, littleEndian) {
  const view = new DataView(output.buffer);
  if (version === 1) {
    view.setInt16(48, 1, littleEndian);
    view.setInt16(70, 2, littleEndian);
    view.setInt16(72, 8, littleEndian);
    view.setFloat32(108, offset, littleEndian);
    view.setFloat32(112, 1, littleEndian);
    view.setFloat32(116, 0, littleEndian);
    view.setFloat32(124, 5, littleEndian);
    view.setFloat32(128, 0, littleEndian);
  } else {
    view.setInt16(12, 2, littleEndian);
    view.setInt16(14, 8, littleEndian);
    view.setBigInt64(48, 1n, littleEndian);
    view.setBigInt64(168, BigInt(offset), littleEndian);
    view.setFloat64(176, 1, littleEndian);
    view.setFloat64(184, 0, littleEndian);
    view.setFloat64(192, 5, littleEndian);
    view.setFloat64(200, 0, littleEndian);
  }
}

async function gzipBuffer(buffer) {
  if (typeof CompressionStream === "undefined") return null;
  const stream = new Blob([buffer]).stream().pipeThrough(new CompressionStream("gzip"));
  return new Response(stream).arrayBuffer();
}

async function exportMask() {
  if (!volume) return;
  elements.exportMask.disabled = true;
  setStatus("Preparing the three-dimensional mask…");
  try {
    const minimumOffset = volume.niftiVersion === 1 ? 352 : 544;
    const offset = Math.max(minimumOffset, Math.ceil(Number(volume.header.vox_offset)));
    const output = new Uint8Array(offset + volume.mask.length);
    const sourceHeader = new Uint8Array(volume.rawBuffer, 0, Math.min(offset, volume.rawBuffer.byteLength));
    output.set(sourceHeader, 0);
    updateNiftiHeader(output, volume.niftiVersion, offset, volume.header.littleEndian);
    output.set(volume.mask, offset);

    const sourceWasCompressed = volume.fileName.toLowerCase().endsWith(".gz");
    let downloadBuffer = output.buffer;
    let extension = ".nii";
    if (sourceWasCompressed) {
      const compressed = await gzipBuffer(output.buffer);
      if (compressed) {
        downloadBuffer = compressed;
        extension = ".nii.gz";
      }
    }

    const baseName = volume.fileName.replace(/\.nii(\.gz)?$/i, "") || "mri";
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([downloadBuffer], { type: "application/octet-stream" }));
    link.download = `${baseName}_manual_mask${extension}`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    const compressionNote = sourceWasCompressed && extension === ".nii" ? " The browser saved an uncompressed NIfTI file." : "";
    setStatus(`3D mask exported with ${annotatedVoxels.toLocaleString()} annotated voxels.${compressionNote}`, "success");
  } catch (error) {
    console.error(error);
    setStatus(`The mask could not be exported: ${error.message}`, "error");
  } finally {
    elements.exportMask.disabled = false;
  }
}

async function loadVolume(file) {
  if (!file) return;
  elements.viewControls.disabled = true;
  elements.drawControls.disabled = true;
  setStatus(`Loading ${file.name}…`);
  try {
    if (typeof nifti === "undefined") throw new Error("NIfTI reader did not load");
    let rawBuffer = await file.arrayBuffer();
    if (nifti.isCompressed(rawBuffer)) rawBuffer = nifti.decompress(rawBuffer);
    if (!nifti.isNIFTI(rawBuffer)) throw new Error("The selected file is not a valid NIfTI volume");

    const niftiVersion = nifti.isNIFTI1(rawBuffer) ? 1 : 2;
    const header = nifti.readHeader(rawBuffer);
    if (header.isHDR) throw new Error("Paired .hdr/.img files are not supported; use a single .nii file");
    const dimensions = [Number(header.dims[1]), Number(header.dims[2]), Number(header.dims[3])];
    if (dimensions.some((value) => !Number.isInteger(value) || value < 1)) throw new Error("The volume dimensions are invalid");
    if (Number(header.dims[4] || 1) > 1) throw new Error("Only three-dimensional NIfTI volumes are supported");
    const voxelCount = dimensions[0] * dimensions[1] * dimensions[2];
    if (voxelCount > 150000000) throw new Error("This volume is too large for safe browser annotation");

    const imageBuffer = nifti.readImage(header, rawBuffer);
    const slope = Number(header.scl_slope) || 1;
    const intercept = Number(header.scl_inter) || 0;
    const readValue = createVoxelReader(imageBuffer, Number(header.datatypeCode), Boolean(header.littleEndian), slope, intercept);
    const intensityWindow = calculateWindow(readValue, voxelCount);
    const voxelSizes = [Number(header.pixDims[1]), Number(header.pixDims[2]), Number(header.pixDims[3])];

    volume = {
      fileName: file.name,
      rawBuffer,
      header,
      niftiVersion,
      dimensions,
      voxelSizes,
      voxelCount,
      readValue,
      window: intensityWindow,
      mask: new Uint8Array(voxelCount),
      slicePositions: {
        axial: Math.floor(dimensions[2] / 2),
        coronal: Math.floor(dimensions[1] / 2),
        sagittal: Math.floor(dimensions[0] / 2)
      }
    };

    currentPlane = "axial";
    currentSlice = volume.slicePositions.axial;
    annotatedVoxels = 0;
    undoStack = [];
    elements.undo.disabled = true;
    elements.volumeName.textContent = file.name;
    elements.dimensions.textContent = dimensions.join(" × ");
    elements.voxelSize.textContent = `${voxelSizes.map(formatNumber).join(" × ")} mm`;
    elements.emptyViewer.classList.add("hidden");
    elements.viewControls.disabled = false;
    elements.drawControls.disabled = false;
    updateAnnotatedCount();
    setPlane("axial");
    setStatus(`Volume loaded. Automatic display window: ${formatNumber(intensityWindow.low)} to ${formatNumber(intensityWindow.high)}.`, "success");
  } catch (error) {
    volume = null;
    elements.volumeName.textContent = "No volume loaded";
    elements.dimensions.textContent = "-";
    elements.voxelSize.textContent = "-";
    elements.emptyViewer.classList.remove("hidden");
    setStatus(error.message, "error");
  }
}

elements.file.addEventListener("change", () => loadVolume(elements.file.files[0]));
elements.planeButtons.forEach((button) => button.addEventListener("click", () => setPlane(button.dataset.plane)));
elements.sliceSlider.addEventListener("input", () => {
  if (!volume) return;
  currentSlice = Number(elements.sliceSlider.value);
  volume.slicePositions[currentPlane] = currentSlice;
  renderSlice();
});
elements.brushSize.addEventListener("input", () => { elements.brushValue.textContent = `${elements.brushSize.value} voxels`; });
elements.opacity.addEventListener("input", () => {
  elements.opacityValue.textContent = `${elements.opacity.value}%`;
  scheduleRender();
});
elements.undo.addEventListener("click", undoLastStroke);
elements.clearSlice.addEventListener("click", clearCurrentSlice);
elements.clearVolume.addEventListener("click", clearWholeVolume);
elements.exportMask.addEventListener("click", exportMask);

elements.canvas.addEventListener("pointerdown", (event) => {
  if (!volume) return;
  event.preventDefault();
  drawing = true;
  activeStroke = new Map();
  previousPoint = null;
  elements.canvas.setPointerCapture(event.pointerId);
  drawTo(pointFromEvent(event));
});
elements.canvas.addEventListener("pointermove", (event) => {
  if (drawing) drawTo(pointFromEvent(event));
});
elements.canvas.addEventListener("pointerup", finishStroke);
elements.canvas.addEventListener("pointercancel", finishStroke);

document.addEventListener("keydown", (event) => {
  if (!volume || event.target.matches("input, select")) return;
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
    event.preventDefault();
    undoLastStroke();
    return;
  }
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    const direction = event.key === "ArrowLeft" ? -1 : 1;
    const geometry = planeGeometry();
    currentSlice = Math.max(0, Math.min(geometry.maximum, currentSlice + direction));
    elements.sliceSlider.value = String(currentSlice);
    volume.slicePositions[currentPlane] = currentSlice;
    renderSlice();
  }
});
