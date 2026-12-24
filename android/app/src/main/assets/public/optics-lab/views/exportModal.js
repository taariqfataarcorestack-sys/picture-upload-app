import { buildSpecJson, buildSpecMarkdown } from "../utils/blueprintCalc.js";
import {
  state,
  exportDialog,
  exportPreview,
  exportBtn,
  exportCloseBtn,
  exportFmtMd,
  exportFmtJson,
  exportCopyBtn,
  exportDownloadBtn,
} from "../state.js";

function getExportContent() {
  const ids = Array.from(state.enabledUpgradeIds);
  return state.exportFormat === "json" ? buildSpecJson(ids) : buildSpecMarkdown(ids);
}

function updateExportModal() {
  exportFmtMd.setAttribute("aria-pressed", String(state.exportFormat === "md"));
  exportFmtJson.setAttribute("aria-pressed", String(state.exportFormat === "json"));
  exportPreview.textContent = getExportContent();
}

export function openExportModal() {
  updateExportModal();
  if (!exportDialog.open) exportDialog.showModal();
}

exportBtn.addEventListener("click", openExportModal);
exportCloseBtn.addEventListener("click", () => exportDialog.close());
exportDialog.addEventListener("click", (e) => {
  if (e.target === exportDialog) exportDialog.close();
});
exportFmtMd.addEventListener("click", () => {
  state.exportFormat = "md";
  updateExportModal();
});
exportFmtJson.addEventListener("click", () => {
  state.exportFormat = "json";
  updateExportModal();
});
exportCopyBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(getExportContent());
    const orig = exportCopyBtn.textContent;
    exportCopyBtn.textContent = "Copied!";
    setTimeout(() => {
      exportCopyBtn.textContent = orig;
    }, 1500);
  } catch {
    exportCopyBtn.textContent = "Copy unavailable";
  }
});
exportDownloadBtn.addEventListener("click", () => {
  const content = getExportContent();
  const isJson = state.exportFormat === "json";
  const blob = new Blob([content], { type: isJson ? "application/json" : "text/markdown" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = isJson ? "optics-lab-pipeline-spec.json" : "optics-lab-pipeline-brief.md";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
});

/* -------------------------------------------------------------------------- */
/* Router Boot                                                                */
/* -------------------------------------------------------------------------- */
