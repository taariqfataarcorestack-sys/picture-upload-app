import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.join(__dirname, "..");

/**
 * Shared Live Lab scene registry used for background startup pre-processing,
 * fast cached thumbnails, and instant `/api/lab/scene/:sceneId` responses.
 * Ordered so the fastest scenes warm up first and are immediately available.
 */
export const LAB_SCENES = [
  {
    id: "backlit-portrait",
    title: "Backlit Golden-Hour Portrait",
    filePath: path.join(ROOT_DIR, "frontend", "assets", "optics-lab", "backlit-portrait.jpg"),
  },
  {
    id: "limestone-courtyard",
    title: "Sunlit Limestone Courtyard",
    filePath: path.join(ROOT_DIR, "frontend", "assets", "optics-lab", "limestone-courtyard.jpg"),
  },
  {
    id: "rain-street",
    title: "Low-Light Rain-Slicked Street",
    filePath: path.join(ROOT_DIR, "frontend", "assets", "optics-lab", "rain-street.jpg"),
  },
  {
    id: "baboon",
    title: "Mandrill Fur & Whiskers",
    filePath: path.join(ROOT_DIR, "public", "assets", "aistudio", "baboon_8268f3c3.jpg"),
  },
  {
    id: "butterfly",
    title: "Monarch Butterfly Macro",
    filePath: path.join(ROOT_DIR, "public", "assets", "aistudio", "butterfly_06977bae.jpg"),
  },
  {
    id: "peppers",
    title: "Glossy Peppers Speculars",
    filePath: path.join(ROOT_DIR, "public", "assets", "aistudio", "images_634233b3.jpg"),
  },
  {
    id: "wedding-selfie",
    title: "Outdoor Wedding Selfie",
    filePath: path.join(ROOT_DIR, "public", "assets", "aistudio", "DSC_0430E1_2593fe62.JPG"),
  },
];

export const LAB_SCENE_BY_ID = new Map(LAB_SCENES.map((s) => [s.id, s]));
