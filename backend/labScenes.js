import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.join(__dirname, "..");
const LAB_ASSETS_DIR = path.join(ROOT_DIR, "frontend", "assets", "optics-lab");

const CANDIDATE_SCENES = [
  {
    id: "backlit-portrait",
    title: "Backlit Golden-Hour Portrait",
    filePath: path.join(LAB_ASSETS_DIR, "backlit-portrait.jpg"),
  },
  {
    id: "limestone-courtyard",
    title: "Sunlit Limestone Courtyard",
    filePath: path.join(LAB_ASSETS_DIR, "limestone-courtyard.jpg"),
  },
  {
    id: "rain-street",
    title: "Low-Light Rain-Slicked Street",
    filePath: path.join(LAB_ASSETS_DIR, "rain-street.jpg"),
  },
  {
    id: "baboon",
    title: "Mandrill Fur & Whiskers",
    filePath: path.join(LAB_ASSETS_DIR, "baboon.jpg"),
  },
  {
    id: "butterfly",
    title: "Monarch Butterfly Macro",
    filePath: path.join(LAB_ASSETS_DIR, "butterfly.jpg"),
  },
  {
    id: "peppers",
    title: "Glossy Peppers Speculars",
    filePath: path.join(LAB_ASSETS_DIR, "peppers.jpg"),
  },
  {
    id: "bride-portrait",
    title: "Bridal Ivory Portrait",
    filePath: path.join(LAB_ASSETS_DIR, "bride-portrait.jpg"),
  },
  {
    id: "wedding-selfie",
    title: "Outdoor Wedding Selfie",
    filePath: path.join(LAB_ASSETS_DIR, "wedding-selfie.jpg"),
  },
];

/**
 * Shared Live Lab scene registry containing all verified permanent assets
 * stored inside `frontend/assets/optics-lab/`.
 */
export const LAB_SCENES = CANDIDATE_SCENES.filter((scene) => fs.existsSync(scene.filePath));
export const LAB_SCENE_BY_ID = new Map(LAB_SCENES.map((s) => [s.id, s]));
