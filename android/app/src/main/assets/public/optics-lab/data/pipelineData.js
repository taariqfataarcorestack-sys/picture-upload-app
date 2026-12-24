export { SILICON_BLOCKS, PIPELINE_PHASES } from "./phasesAndBlocks.js";
import { STAGES_CAPTURE } from "./stagesCapture.js";
import { STAGES_FINISH } from "./stagesFinish.js";
export { CAPTURE_MODE_ROUTES } from "./modeRoutes.js";
export { ARCHITECTURE_UPGRADES } from "./upgrades.js";
export { SAMPLE_SCENES } from "./sampleScenes.js";

export const PIPELINE_STAGES = [...STAGES_CAPTURE, ...STAGES_FINISH];
