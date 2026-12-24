import { ROUTE_TO_VIEW, state, syncNavTabs, navigate, setRenderer } from "./state.js";
import { renderPipelineFlowView } from "./views/pipelineView.js";
import { renderModeRoutingView } from "./views/routingView.js";
import { renderLiveLabView } from "./views/labView.js";
import { renderBlueprintView } from "./views/blueprintView.js";
import "./views/exportModal.js";
import { abortEngineRequests, prefetchAllLabScenes } from "./views/labEngine.js";

function renderCurrentView() {
  syncNavTabs();
  if (state.view === "routing") renderModeRoutingView();
  else if (state.view === "lab") renderLiveLabView();
  else if (state.view === "blueprint") renderBlueprintView();
  else renderPipelineFlowView();
}

window.addEventListener("pagehide", abortEngineRequests);

setRenderer(renderCurrentView);

document.querySelectorAll("[data-route]").forEach((el) => {
  el.addEventListener("click", (e) => {
    e.preventDefault();
    navigate(el.dataset.route);
  });
});

window.addEventListener("popstate", () => {
  state.view = ROUTE_TO_VIEW.get(window.location.pathname) || "pipeline";
  syncNavTabs();
  renderCurrentView();
});

syncNavTabs();
renderCurrentView();
// Warm browser memory with all server-cached Live Lab scenes during idle time
prefetchAllLabScenes();
