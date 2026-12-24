export function isNativeApp() {
  if (typeof window === "undefined") return false;
  const cap = window.Capacitor;
  if (cap && typeof cap.isNativePlatform === "function") {
    return Boolean(cap.isNativePlatform());
  }
  return (
    window.location.protocol === "capacitor:" ||
    window.location.protocol === "file:" ||
    Boolean(window.__PICTURE_STUDIO_STANDALONE__)
  );
}

export function getApiBaseUrl() {
  if (typeof window === "undefined") return "";
  try {
    const saved = window.localStorage.getItem("picture_studio_api_url");
    if (saved && /^https?:\/\//i.test(saved.trim())) {
      return saved.trim().replace(/\/+$/, "");
    }
  } catch {
    // Ignore storage access restrictions
  }
  return isNativeApp() ? "" : window.location.origin;
}

export function hasBackendApi() {
  return Boolean(getApiBaseUrl());
}

export function apiUrl(path) {
  const base = getApiBaseUrl();
  if (!base) return path;
  return `${base}${path.startsWith("/") ? path : `/${path}`}`;
}

export function resolveSceneSrc(scene) {
  if (!scene) return "";
  if (scene.id === "__upload__" || String(scene.src || "").startsWith("blob:")) {
    return scene.src;
  }
  if (!hasBackendApi()) {
    return scene.staticSrc || `/assets/optics-lab/${scene.id}.jpg`;
  }
  const base = getApiBaseUrl();
  if (base && base !== window.location.origin) {
    return `${base}${scene.src}`;
  }
  return scene.src;
}

export function resolveSceneThumb(scene) {
  if (!scene) return "";
  if (!hasBackendApi()) {
    return scene.staticSrc || `/assets/optics-lab/${scene.id}.jpg`;
  }
  const base = getApiBaseUrl();
  const target = scene.thumb || scene.src;
  if (base && base !== window.location.origin && String(target).startsWith("/")) {
    return `${base}${target}`;
  }
  return target;
}
