import { processingStatus, processingProgress, processingStepElements } from "./dom.js";

export function setProcessingStatus(message, progress = null, isError = false) {
  processingStatus.textContent = message;
  processingStatus.dataset.error = isError ? "true" : "false";
  if (progress === "indeterminate") {
    processingProgress.hidden = false;
    processingProgress.removeAttribute("value");
  } else if (typeof progress === "number") {
    processingProgress.hidden = false;
    processingProgress.value = progress;
  } else {
    processingProgress.hidden = true;
    processingProgress.value = 0;
  }
}

export function resetProcessingSteps() {
  processingStepElements.forEach((element) => {
    element.dataset.status = "pending";
    element.querySelector(".step-status").textContent = "Waiting";
    element.querySelector(".step-progress").textContent = "";
  });
}

export function renderProcessingProgress(payload) {
  let completed = 0;
  let activeProgress = 0;
  let activeLabel = "";

  payload.steps.forEach((step) => {
    const element = processingStepElements.get(step.id);
    if (!element) return;
    element.dataset.status = step.status;
    if (step.status === "done") {
      completed += 1;
      element.querySelector(".step-status").textContent = "Done";
      element.querySelector(".step-progress").textContent = "";
    } else if (step.status === "running") {
      activeProgress = step.progress || 0;
      activeLabel = step.label;
      element.querySelector(".step-status").textContent = "Running";
      element.querySelector(".step-progress").textContent = activeProgress > 0
        ? `${Math.round(activeProgress)}%`
        : "";
    } else if (step.status === "error") {
      element.querySelector(".step-status").textContent = "Error";
    } else {
      element.querySelector(".step-status").textContent = "Waiting";
      element.querySelector(".step-progress").textContent = "";
    }
  });

  if (payload.state === "queued") {
    setProcessingStatus("Preparing processing slot...", "indeterminate");
  } else if (payload.state === "processing" && activeLabel) {
    const pct = ((completed + activeProgress / 100) / payload.steps.length) * 100;
    const detail = activeProgress > 0 ? ` (${Math.round(activeProgress)}%)` : "";
    setProcessingStatus(`${activeLabel}${detail}`, pct);
  } else if (payload.state === "completed") {
    setProcessingStatus("All six stages complete.", 100);
  } else if (payload.state === "failed") {
    setProcessingStatus("Processing stopped before completion.", null, true);
  }
}

export async function monitorProgress(requestId, isFinished, onProgress) {
  const update = async () => {
    const response = await fetch(`/api/progress/${requestId}`, { cache: "no-store" });
    if (response.status === 404) return;
    if (!response.ok) throw new Error(`Progress endpoint returned HTTP ${response.status}.`);
    onProgress(await response.json());
  };

  while (!isFinished()) {
    try {
      await update();
    } catch {
      // transient poll failure ignored while request is active
    }
    await new Promise((resolve) => setTimeout(resolve, 260));
  }

  try {
    await update();
  } catch {
    // final poll best-effort
  }
}

export function createRequestId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) =>
    byte.toString(16).padStart(2, "0"),
  ).join("");
}

export function markRunningStepAsFailed() {
  processingStepElements.forEach((element) => {
    if (element.dataset.status === "running") {
      element.dataset.status = "error";
      element.querySelector(".step-status").textContent = "Error";
      element.querySelector(".step-progress").textContent = "";
    }
  });
}
