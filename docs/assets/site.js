const cases = {
  lungs: {
    id: "s0070_z0194",
    displayId: "s0070 z0194",
    organ: "Lungs",
    dice: "0.995"
  },
  heart: {
    id: "s0455_z0047",
    displayId: "s0455 z0047",
    organ: "Heart",
    dice: "0.979"
  },
  liver: {
    id: "s0536_z0218",
    displayId: "s0536 z0218",
    organ: "Liver",
    dice: "0.993"
  },
  kidneys: {
    id: "s0212_z0217",
    displayId: "s0212 z0217",
    organ: "Kidneys",
    dice: "0.982"
  },
  spleen: {
    id: "s0212_z0230",
    displayId: "s0212 z0230",
    organ: "Spleen",
    dice: "0.992"
  }
};

const caseSelect = document.querySelector("#case-select");
const opacity = document.querySelector("#opacity");
const opacityValue = document.querySelector("#opacity-value");
const organPill = document.querySelector("#case-organ");
const caseId = document.querySelector("#case-id");
const caseDice = document.querySelector("#case-dice");
const originalImage = document.querySelector("#original-image");
const referenceImage = document.querySelector("#reference-image");
const predictionImage = document.querySelector("#prediction-image");
const referenceOverlay = document.querySelector("#reference-overlay");
const predictionOverlay = document.querySelector("#prediction-overlay");

function updateCase() {
  const key = caseSelect.value;
  const current = cases[key];
  const base = `assets/demo/${current.id}`;

  originalImage.src = `${base}.png`;
  referenceImage.src = `${base}.png`;
  predictionImage.src = `${base}.png`;
  referenceOverlay.src = `${base}_reference.png`;
  predictionOverlay.src = `${base}_prediction.png`;
  organPill.textContent = current.organ;
  organPill.className = `organ-pill ${key}`;
  caseId.textContent = current.displayId;
  caseDice.textContent = current.dice;
}

function updateOpacity() {
  const value = Number(opacity.value);
  opacityValue.textContent = `${value}%`;
  document.querySelectorAll(".adjustable-overlay").forEach((element) => {
    element.style.opacity = String(value / 100);
  });
}

caseSelect.addEventListener("change", updateCase);
opacity.addEventListener("input", updateOpacity);
updateCase();
updateOpacity();
