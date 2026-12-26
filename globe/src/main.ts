import "./styles.css";
import { loadEarthDots } from "./data/earthDots";
import { loadManifest } from "./data/manifestLoader";
import { GlobeApp } from "./scene/GlobeApp";

function createBootElement(message: string, isError = false): HTMLDivElement {
  const wrap = document.createElement("div");
  wrap.className = isError ? "boot-state is-error" : "boot-state";
  if (!isError) {
    const spinner = document.createElement("div");
    spinner.className = "boot-spinner";
    spinner.setAttribute("aria-hidden", "true");
    wrap.appendChild(spinner);
  }
  const text = document.createElement("div");
  text.textContent = message;
  wrap.appendChild(text);
  return wrap;
}

async function bootstrap(): Promise<void> {
  const root = document.getElementById("app");
  if (!root) {
    throw new Error("Missing #app container element.");
  }

  const loaderEl = createBootElement("Loading point-cloud globe…");
  root.appendChild(loaderEl);

  try {
    const [manifest, earthDots] = await Promise.all([
      loadManifest(),
      loadEarthDots(),
    ]);
    loaderEl.remove();

    const app = new GlobeApp(root, manifest, earthDots);

    // Task 7 hooks lazy dynamic import of ./ui/DirectorPanel here when ?director=1
    // and import.meta.env.VITE_ENABLE_DIRECTOR !== "false".
    window.addEventListener("beforeunload", () => app.dispose(), { once: true });
  } catch (error) {
    loaderEl.remove();
    const message =
      error instanceof Error
        ? error.message
        : "Unable to load globe assets.";
    root.appendChild(createBootElement(`Failed to initialize globe: ${message}`, true));
  }
}

void bootstrap();
