import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.join(__dirname, "..");
const FRONTEND_DIR = path.join(ROOT_DIR, "frontend");
const OUT_DIR = path.join(ROOT_DIR, "dist-web");

function walkJs(dir) {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) return walkJs(full);
    return entry.name.endsWith(".js") ? [full] : [];
  });
}

for (const file of [...walkJs(path.join(ROOT_DIR, "backend")), ...walkJs(FRONTEND_DIR)]) {
  execFileSync(process.execPath, ["--check", file], { stdio: "inherit" });
}
console.log("All JS modules syntax-checked.");

fs.rmSync(OUT_DIR, { recursive: true, force: true });
fs.mkdirSync(OUT_DIR, { recursive: true });

function copyDir(src, dest) {
  fs.mkdirSync(dest, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    if (entry.name.endsWith(".test.js") || entry.name === "README.md") continue;
    const srcPath = path.join(src, entry.name);
    const destPath = path.join(dest, entry.name);
    if (entry.isDirectory()) {
      copyDir(srcPath, destPath);
    } else {
      fs.copyFileSync(srcPath, destPath);
    }
  }
}

copyDir(FRONTEND_DIR, OUT_DIR);

const opticsIndex = path.join(OUT_DIR, "optics-lab", "index.html");
if (fs.existsSync(opticsIndex)) {
  const html = fs.readFileSync(opticsIndex, "utf8");
  for (const route of ["pipeline", "routing", "lab", "blueprint"]) {
    const routeDir = path.join(OUT_DIR, "optics-lab", route);
    fs.mkdirSync(routeDir, { recursive: true });
    fs.writeFileSync(path.join(routeDir, "index.html"), html, "utf8");
  }
}

console.log("Standalone web bundle written to dist-web/");
