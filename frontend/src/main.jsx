import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Activity, AlertTriangle, ArrowDownToLine, ArrowUpRight, Box, Brush, Cpu, Eraser, Film, Focus, FolderOpen, Image, Layers3, Maximize2, Moon, RefreshCw, RotateCcw, Smartphone, Sun, Trash2, Undo2, Upload, ZoomIn, ZoomOut } from "lucide-react";
import "@fontsource-variable/geist";
import "./styles.css";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card";
import { Field, FieldDescription, FieldGroup } from "@/components/ui/field";
import { Progress } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";

const sample = "/assets/example.webp";

function sourceAction(action, id) {
  document.dispatchEvent(new CustomEvent("splat:source-action", { detail: { action, id } }));
}

function maskAction(action, value) {
  document.dispatchEvent(new CustomEvent("splat:mask-action", { detail: { action, value } }));
}

function Dashboard() {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"));
  const [view, setView] = useState({
    mode: "photo",
    sceneReady: false,
    hasPhoto: true,
    hybridUrl: null,
    cameraMode: "framed",
  });
  const [progress, setProgress] = useState(undefined);
  const [sources, setSources] = useState({ selected: "example", photos: [], exampleAvailable: false });
  const [autosaves, setAutosaves] = useState({ enabled: false, loading: false, items: [] });
  const autosaveInputRef = useRef(null);
  const [reconMode, setReconMode] = useState({
    mode: "layered",
    locked: false,
    fullQuality: "high",
    fullAutoObjects: false,
    fullExportMeshes: false,
    fullObjectPreset: "vehicles",
    gsRefineAvailable: false,
    sam3dAvailable: false,
  });
  const [maskState, setMaskState] = useState({
    active: false,
    view: "overlay",
    tool: "add",
    brushSize: 24,
    edgeGrow: 0,
    edgeFeather: 1,
    inpaintBg: true,
    canUndo: false,
    dirty: false,
    noSubjectDetected: false,
  });

  useEffect(() => {
    const listener = (event) => setView(event.detail);
    const progressListener = (event) => setProgress(event.detail.value);
    const modeListener = (event) => setReconMode(event.detail);
    const maskListener = (event) => setMaskState(event.detail);
    document.addEventListener("splat:view", listener);
    document.addEventListener("splat:progress", progressListener);
    document.addEventListener("splat:mode", modeListener);
    document.addEventListener("splat:mask", maskListener);
    const sourcesListener = (event) => setSources(event.detail);
    const autosavesListener = (event) => setAutosaves(event.detail);
    document.addEventListener("splat:sources", sourcesListener);
    document.addEventListener("splat:autosaves", autosavesListener);
    if (autosaveInputRef.current) {
      autosaveInputRef.current.webkitdirectory = true;
      autosaveInputRef.current.directory = true;
    }
    import("../../web/app.js").catch((error) => {
      console.error(error);
      const notice = document.getElementById("notice");
      notice.textContent = "Unable to start the studio. Reload the page to retry.";
      document.getElementById("notice-panel").hidden = false;
    });
    return () => {
      document.removeEventListener("splat:view", listener);
      document.removeEventListener("splat:progress", progressListener);
      document.removeEventListener("splat:mode", modeListener);
      document.removeEventListener("splat:mask", maskListener);
      document.removeEventListener("splat:sources", sourcesListener);
      document.removeEventListener("splat:autosaves", autosavesListener);
    };
  }, []);

  function toggleTheme() {
    const next = !dark;
    document.documentElement.classList.toggle("dark", next);
    try { localStorage.setItem("splat-theme", next ? "dark" : "light"); } catch { /* storage can be disabled */ }
    setDark(next);
  }

  return (
    <>
      <header className="topbar">
        <div className="shell top-inner">
          <a className="brand" href="/">
            <span className="brand-icon"><Focus aria-hidden="true" /></span>
            <span><span className="brand-label">Spatial imaging</span><strong>Splat Studio</strong></span>
          </a>
          <div className="top-tools">
            <Badge variant="secondary" id="runtime" role="status">
              <span className="status-dot" aria-hidden="true" /><span id="runtime-text">Checking processor</span>
            </Badge>
            <Button variant="ghost" size="icon" onClick={toggleTheme} aria-label={dark ? "Switch to light mode" : "Switch to dark mode"} title={dark ? "Light mode" : "Dark mode"}>
              {dark ? <Sun aria-hidden="true" /> : <Moon aria-hidden="true" />}
            </Button>
          </div>
        </div>
      </header>

      <main className="shell studio">
        <h1 className="sr-only">Splat Studio photo to 3D</h1>
        <div className="workspace">
          <Card className="source-card" role="region" aria-labelledby="source-title">
            <CardHeader>
              <CardTitle><h2 className="section-title" id="source-title"><Image aria-hidden="true" /> Source</h2></CardTitle>
              <CardDescription>Turn a photo into a spatial scene.</CardDescription>
            </CardHeader>
            <CardContent className="source-content">
              <FieldGroup>
                <Field>
                  <FieldDescription id="drop-caption">Images (JPEG, PNG, WebP) or splats (.ply, .splat)</FieldDescription>
                  <div className="drop-target" id="drop">
                    <input id="file" type="file" accept="image/jpeg,image/png,image/webp" aria-describedby="drop-caption" multiple hidden />
                    <input id="splat-file" type="file" accept=".ply,.splat,.spv1" aria-describedby="drop-caption" multiple hidden />
                    <input id="autosave-folder" ref={autosaveInputRef} type="file" multiple hidden />
                    <Button id="upload" variant="outline" className="w-full" type="button" onClick={() => document.getElementById("file").click()}>
                      <Upload data-icon="inline-start" aria-hidden="true" /> Upload images
                    </Button>
                    <Button id="import-splat" variant="outline" className="w-full mt-2" type="button" onClick={() => document.getElementById("splat-file").click()}>
                      <Box data-icon="inline-start" aria-hidden="true" /> Import splat
                    </Button>
                    <Button id="load-autosave-folder" variant="outline" className="w-full mt-2" type="button" onClick={() => document.getElementById("autosave-folder").click()}>
                      <FolderOpen data-icon="inline-start" aria-hidden="true" /> Load autosave folder
                    </Button>
                  </div>
                </Field>
              </FieldGroup>
              <ul className="source-list" aria-label="Photos">
                <li>
                  <Button className="sample-button w-full" id="example" variant="outline" type="button"
                    disabled={!sources.exampleAvailable} aria-pressed={sources.selected === "example"}
                    onClick={() => sourceAction("select", "example")}>
                    <img src={sample} alt="" width="54" height="36" />
                    <span className="min-w-0 grow text-left"><strong>Eileen Collins</strong><small>Built-in example</small></span>
                    <ArrowUpRight data-icon="inline-end" aria-hidden="true" />
                  </Button>
                </li>
                {sources.photos.map((item) => (
                  <li className="source-row" key={item.id}>
                    <Button className="sample-button min-w-0 w-full" variant="outline" type="button"
                      aria-pressed={sources.selected === item.id}
                      onClick={() => sourceAction("select", item.id)}>
                      {item.kind === "splat" || !item.url ? (
                        <span className="splat-thumb" aria-hidden="true"><Box /></span>
                      ) : (
                        <img src={item.url} alt="" width="54" height="36" loading="lazy" />
                      )}
                      <span className="min-w-0 grow text-left">
                        <strong className="truncate" title={item.name}>{item.name}</strong>
                        <small>{item.status}</small>
                      </span>
                    </Button>
                    <Button size="icon" variant="ghost" type="button" disabled={item.pending}
                      aria-label={`Remove ${item.name}`} onClick={() => sourceAction("remove", item.id)}>
                      <Trash2 aria-hidden="true" />
                    </Button>
                  </li>
                ))}
              </ul>
              {(autosaves.enabled || autosaves.items.length > 0) && (
                <div className="autosave-section">
                  <div className="autosave-header">
                    <span className="mode-label">Saved scenes</span>
                    <Button id="refresh-autosaves" variant="ghost" size="icon" type="button" className="size-6"
                      aria-label="Refresh saved scenes" title="Refresh saved scenes"
                      onClick={() => document.dispatchEvent(new CustomEvent("splat:autosaves-refresh"))}>
                      <RefreshCw aria-hidden="true" />
                    </Button>
                  </div>
                  {autosaves.items.length === 0 ? (
                    <p className="mode-hint">Generated scenes autosave here.</p>
                  ) : (
                    <ul className="autosave-list" aria-label="Saved scenes">
                      {autosaves.items.map((item) => {
                        const modeText = item.mode === "layered" ? "Focus" : "Full Scene";
                        const metaParts = [modeText];
                        if (item.has_hybrid) metaParts.push("Hybrid 3D");
                        if (Number.isFinite(item.splats)) metaParts.push(`${item.splats.toLocaleString()} splats`);
                        return (
                          <li key={item.folder}>
                            <Button className="sample-button w-full" variant="outline" type="button"
                              onClick={() => document.dispatchEvent(new CustomEvent("splat:autosave-load", { detail: { folder: item.folder } }))}>
                              {item.source_url ? (
                                <img src={item.source_url} alt="" width="54" height="36" loading="lazy" />
                              ) : (
                                <span className="splat-thumb" aria-hidden="true"><Box /></span>
                              )}
                              <span className="min-w-0 grow text-left">
                                <strong className="truncate" title={item.folder}>{item.name}</strong>
                                <small>{metaParts.join(" · ")}</small>
                              </span>
                            </Button>
                          </li>
                        );
                      })}
                    </ul>
                  )}
                </div>
              )}
              <Separator />
              <div className="mode-section">
                <span className="mode-label" id="mode-label">Reconstruction mode</span>
                <ToggleGroup
                  type="single"
                  value={reconMode.mode}
                  aria-labelledby="mode-label"
                  variant="outline"
                  size="sm"
                  spacing={1}
                  className="mode-toggle w-full flex-wrap"
                  onValueChange={(value) => {
                    if (value) {
                      document.dispatchEvent(new CustomEvent("splat:mode-select", { detail: { mode: value } }));
                    }
                  }}
                >
                  <ToggleGroupItem id="mode-layered" value="layered" className="min-w-0 flex-1 whitespace-nowrap px-1.5 text-[11px]"
                    disabled={reconMode.locked}>
                    Focus
                  </ToggleGroupItem>
                  <ToggleGroupItem id="mode-full" value="full" className="min-w-0 flex-1 whitespace-nowrap px-1.5 text-[11px]"
                    disabled={reconMode.locked}>
                    Full Scene
                  </ToggleGroupItem>
                </ToggleGroup>
              </div>
              {reconMode.mode === "full" && (
                <div className="mode-section" id="full-options-panel">
                  <span className="mode-label" id="full-quality-label">Full Scene quality</span>
                  <ToggleGroup
                    type="single"
                    value={reconMode.fullQuality || "high"}
                    aria-labelledby="full-quality-label"
                    variant="outline"
                    size="sm"
                    spacing={1}
                    className="mode-toggle w-full flex-wrap"
                    onValueChange={(value) => {
                      if (value) {
                        document.dispatchEvent(new CustomEvent("splat:full-options", { detail: { quality: value } }));
                      }
                    }}
                  >
                    <ToggleGroupItem id="full-quality-fast" value="fast" title="Fast (1024px)" className="min-w-0 flex-1 px-2 text-xs" disabled={reconMode.locked}>
                      Fast
                    </ToggleGroupItem>
                    <ToggleGroupItem id="full-quality-high" value="high" title="High (2560px)" className="min-w-0 flex-1 px-2 text-xs" disabled={reconMode.locked}>
                      High
                    </ToggleGroupItem>
                    <ToggleGroupItem id="full-quality-full" value="full" title="Full Frame" className="min-w-0 flex-1 px-2 text-xs" disabled={reconMode.locked}>
                      Full
                    </ToggleGroupItem>
                  </ToggleGroup>
                  <label className="mt-2 flex items-center gap-2 text-xs" htmlFor="full-auto-objects">
                    <input
                      id="full-auto-objects"
                      type="checkbox"
                      checked={Boolean(reconMode.fullAutoObjects)}
                      disabled={reconMode.locked || !reconMode.sam3dAvailable}
                      onChange={(event) => {
                        document.dispatchEvent(new CustomEvent("splat:full-options", {
                          detail: { autoObjects: event.target.checked },
                        }));
                      }}
                    />
                    <span>Reconstruct objects (SAM 3D)</span>
                  </label>
                  {reconMode.fullAutoObjects && (
                    <div className="mt-2 space-y-2">
                      <label className="flex items-center gap-2 text-xs" htmlFor="full-export-meshes">
                        <input
                          id="full-export-meshes"
                          type="checkbox"
                          checked={Boolean(reconMode.fullExportMeshes)}
                          disabled={reconMode.locked || !reconMode.sam3dAvailable}
                          onChange={(event) => {
                            document.dispatchEvent(new CustomEvent("splat:full-options", {
                              detail: { exportMeshes: event.target.checked },
                            }));
                          }}
                        />
                        <span>Export 3D meshes (UV PNG)</span>
                      </label>
                      <div>
                        <span className="mode-label" id="full-preset-label">Objects scope</span>
                        <ToggleGroup
                          type="single"
                          value={reconMode.fullObjectPreset || "vehicles"}
                          aria-labelledby="full-preset-label"
                          variant="outline"
                          size="sm"
                          spacing={1}
                          className="mode-toggle w-full"
                          onValueChange={(value) => {
                            if (value) {
                              document.dispatchEvent(new CustomEvent("splat:full-options", { detail: { objectPreset: value } }));
                            }
                          }}
                        >
                          <ToggleGroupItem id="full-preset-vehicles" value="vehicles" className="min-w-0 flex-1 px-1.5 text-[11px]" disabled={reconMode.locked}>
                            Vehicles
                          </ToggleGroupItem>
                          <ToggleGroupItem id="full-preset-street" value="street" className="min-w-0 flex-1 px-1.5 text-[11px]" disabled={reconMode.locked}>
                            Street
                          </ToggleGroupItem>
                          <ToggleGroupItem id="full-preset-all" value="all" className="min-w-0 flex-1 px-1.5 text-[11px]" disabled={reconMode.locked}>
                            All
                          </ToggleGroupItem>
                        </ToggleGroup>
                      </div>
                    </div>
                  )}
                  <p className="mt-1 text-[11px] text-muted-foreground">
                    {reconMode.gsRefineAvailable
                      ? "MoGe-3 + Full-SH 3DGS + Tiled Difix"
                      : "Quick MoGe-3 fallback (CUDA gs-refine unavailable)"}
                  </p>
                </div>
              )}
              <Button id="generate" className="w-full" type="button" disabled>
                <Layers3 data-icon="inline-start" aria-hidden="true" /> Generate scene
              </Button>
              <Button variant="outline" className="w-full" asChild>
                <a id="download-scene" hidden download><ArrowDownToLine data-icon="inline-start" aria-hidden="true" /> Download preview (.splat)</a>
              </Button>
              <Button id="download-ply" variant="outline" className="w-full" type="button" hidden>
                <ArrowDownToLine data-icon="inline-start" aria-hidden="true" /><span id="download-ply-label">Download PLY</span>
              </Button>
              <Button id="download-video" variant="outline" className="w-full" type="button" hidden>
                <Film data-icon="inline-start" aria-hidden="true" /><span id="download-video-label">Download loop video</span>
              </Button>
              {progress !== undefined && <Progress value={progress} aria-label="Scene processing progress" />}
              <Alert id="notice-panel" role="status" hidden><AlertDescription id="notice" /></Alert>
            </CardContent>
          </Card>

          <Card className="preview-card" role="region" aria-labelledby="scene-title">
            <CardHeader className="preview-header">
              <div className="min-w-0">
                <CardTitle><h2 className="section-title" id="scene-title"><Box aria-hidden="true" /> Spatial preview</h2></CardTitle>
                <CardDescription id="source-current">Eileen Collins</CardDescription>
              </div>
              <ToggleGroup type="single" value={view.mode} aria-label="Preview mode" variant="outline" size="sm" hidden={maskState.active}>
                <ToggleGroupItem id="view-photo" value="photo" disabled={view.hasPhoto === false}>Photo</ToggleGroupItem>
                <ToggleGroupItem id="view-scene" value="scene" disabled={!view.sceneReady}>3D scene</ToggleGroupItem>
                {view.hybridUrl && (
                  <ToggleGroupItem id="view-hybrid" value="hybrid">Hybrid 3D</ToggleGroupItem>
                )}
              </ToggleGroup>
            </CardHeader>
            <CardContent className="preview-content">
              <figure id="stage">
                <div className="scene-frame">
                  <img id="photo" src={sample} alt="NASA astronaut Eileen Collins" width="512" height="512" fetchPriority="high" />
                  <canvas id="mask-canvas" aria-label="Subject mask editor. Paint to add or erase the foreground subject." hidden={!maskState.active} />
                  <canvas id="canvas" aria-label="Interactive 3D scene. Use arrows to look around, plus or minus to zoom, and Shift plus drag to pan." tabIndex={0} hidden />
                  {view.mode === "hybrid" && view.hybridUrl && (
                    <iframe
                      id="hybrid-frame"
                      title="Hybrid Mesh and 3DGS Viewer"
                      src={`${view.hybridUrl}&embed=1`}
                      style={{ position: "absolute", inset: 0, width: "100%", height: "100%", border: 0 }}
                      allowFullScreen
                    />
                  )}
                </div>
                <Badge id="view-tag" className="view-tag" variant="secondary">Example photo</Badge>
              </figure>
              {maskState.active && (
                <div className="mask-editor-panel" role="region" aria-label="Mask preview controls">
                  {maskState.noSubjectDetected && (
                    <Alert className="mask-warning" role="status">
                      <AlertTriangle aria-hidden="true" />
                      <AlertDescription>
                        No clear subject detected. Paint the subject manually or switch to Full Scene.
                      </AlertDescription>
                    </Alert>
                  )}
                  <div className="mask-toolbar">
                    <div className="mask-tool-group">
                      <ToggleGroup type="single" value={maskState.view} aria-label="Mask view" variant="outline" size="sm"
                        onValueChange={(value) => value && maskAction("view", value)}>
                        <ToggleGroupItem id="mask-view-overlay" value="overlay">Overlay</ToggleGroupItem>
                        <ToggleGroupItem id="mask-view-cutout" value="cutout">Cutout</ToggleGroupItem>
                      </ToggleGroup>
                      <ToggleGroup type="single" value={maskState.tool} aria-label="Brush tool" variant="outline" size="sm"
                        onValueChange={(value) => value && maskAction("tool", value)}>
                        <ToggleGroupItem id="mask-tool-add" value="add"><Brush aria-hidden="true" /> Add</ToggleGroupItem>
                        <ToggleGroupItem id="mask-tool-erase" value="erase"><Eraser aria-hidden="true" /> Erase</ToggleGroupItem>
                      </ToggleGroup>
                      <ToggleGroup type="single" value={maskState.inpaintBg ? "on" : "off"} aria-label="Background inpainting" variant="outline" size="sm"
                        onValueChange={(value) => value && maskAction("inpaintBg", value === "on")}>
                        <ToggleGroupItem id="mask-inpaint-on" value="on">Inpaint</ToggleGroupItem>
                        <ToggleGroupItem id="mask-inpaint-off" value="off">No inpaint</ToggleGroupItem>
                      </ToggleGroup>
                      <Button id="mask-undo" variant="outline" size="sm" type="button" disabled={!maskState.canUndo}
                        onClick={() => maskAction("undo")}>
                        <Undo2 data-icon="inline-start" aria-hidden="true" /> Undo
                      </Button>
                      <Button id="mask-reset" variant="outline" size="sm" type="button" disabled={!maskState.dirty}
                        onClick={() => maskAction("reset")}>
                        <RotateCcw data-icon="inline-start" aria-hidden="true" /> Reset
                      </Button>
                    </div>
                    <div className="mask-sliders">
                      <label className="mask-slider" htmlFor="mask-brush-size">
                        <span>Brush <strong>{maskState.brushSize}px</strong></span>
                        <input id="mask-brush-size" type="range" min="4" max="80" step="2" value={maskState.brushSize}
                          onChange={(e) => maskAction("brushSize", Number(e.target.value))} />
                      </label>
                      <label className="mask-slider" htmlFor="mask-edge-grow">
                        <span>Edge grow <strong>{maskState.edgeGrow > 0 ? `+${maskState.edgeGrow}` : maskState.edgeGrow}px</strong></span>
                        <input id="mask-edge-grow" type="range" min="-10" max="10" step="1" value={maskState.edgeGrow}
                          onChange={(e) => maskAction("edgeGrow", Number(e.target.value))} />
                      </label>
                      <label className="mask-slider" htmlFor="mask-edge-feather">
                        <span>Edge softness <strong>{maskState.edgeFeather}px</strong></span>
                        <input id="mask-edge-feather" type="range" min="0" max="10" step="1" value={maskState.edgeFeather}
                          onChange={(e) => maskAction("edgeFeather", Number(e.target.value))} />
                      </label>
                    </div>
                    <div className="mask-actions">
                      <Button id="mask-switch-full" variant="outline" size="sm" type="button"
                        onClick={() => maskAction("switchFull")}>
                        Switch to Full Scene
                      </Button>
                      <Button id="mask-reconstruct" size="sm" type="button"
                        onClick={() => maskAction("reconstruct")}>
                        <Layers3 data-icon="inline-start" aria-hidden="true" /> Reconstruct 3D
                      </Button>
                    </div>
                  </div>
                </div>
              )}
            </CardContent>
            <CardFooter className="preview-footer">
              <p id="scene-help" role="status">Upload a photo or open the example.</p>
              <div className="preview-actions">
                {view.mode === "scene" && (
                  <ToggleGroup
                    id="camera-mode-toggle"
                    type="single"
                    value={view.cameraMode === "free" ? "free" : "framed"}
                    aria-label="Camera navigation mode"
                    variant="outline"
                    size="sm"
                    onValueChange={(value) => {
                      if (value) {
                        document.dispatchEvent(new CustomEvent("splat:camera-mode", {
                          detail: { cameraMode: value },
                        }));
                      }
                    }}
                  >
                    <ToggleGroupItem id="camera-mode-framed" value="framed">Framed</ToggleGroupItem>
                    <ToggleGroupItem id="camera-mode-free" value="free">Free 3D</ToggleGroupItem>
                  </ToggleGroup>
                )}
                <div id="zoom-controls" className="zoom-controls" role="group" aria-label="Zoom controls" hidden>
                  <Button id="zoom-out" variant="outline" size="sm" type="button" aria-label="Zoom out" title="Zoom out"><ZoomOut aria-hidden="true" /></Button>
                  <Button id="zoom-reset" variant="outline" size="sm" type="button" aria-label="Reset zoom to 100%" title="Reset zoom to 100%">100%</Button>
                  <Button id="zoom-in" variant="outline" size="sm" type="button" aria-label="Zoom in" title="Zoom in"><ZoomIn aria-hidden="true" /></Button>
                </div>
                <Button id="phone-motion" variant="outline" size="sm" type="button" aria-pressed="false" hidden><Smartphone data-icon="inline-start" aria-hidden="true" /> Phone motion</Button>
                <Button id="reset" variant="outline" size="sm" type="button" hidden><RotateCcw data-icon="inline-start" aria-hidden="true" /> Reset view</Button>
                <Button id="expand" variant="ghost" size="icon" type="button" aria-label="Expand preview" title="Expand preview" hidden><Maximize2 aria-hidden="true" /></Button>
                {view.hybridUrl && (
                  <Button variant="outline" size="sm" asChild>
                    <a id="open-hybrid-fullscreen" href={view.hybridUrl} target="_blank" rel="noopener noreferrer">
                      <ArrowUpRight data-icon="inline-start" aria-hidden="true" /> Open Fullscreen
                    </a>
                  </Button>
                )}
              </div>
            </CardFooter>
          </Card>

          <Card className="details-card" role="region" aria-labelledby="details-title">
            <CardHeader>
              <CardTitle><h2 className="section-title" id="details-title"><Layers3 aria-hidden="true" /> Scene details</h2></CardTitle>
              <CardDescription id="scene-info">Ready when a 3D scene loads.</CardDescription>
            </CardHeader>
            <CardContent className="details-content">
              <dl className="metrics">
                <div className="metric metric-primary"><dt>Preview splats</dt><dd id="metric-preview">—</dd></div>
                <div className="metric"><dt>Predicted</dt><dd id="metric-predicted">—</dd></div>
                <div className="metric"><dt>Inference</dt><dd id="metric-inference">—</dd></div>
              </dl>
              <Separator />
              <div className="processor-detail">
                <h3 className="section-title"><Cpu aria-hidden="true" /> Runtime</h3>
                <p id="processor-detail">Checking processor…</p>
              </div>
            </CardContent>
          </Card>

          <Card className="workflow-card" role="region" aria-labelledby="workflow-title">
            <CardHeader className="workflow-header">
              <div>
                <CardTitle><h2 className="section-title" id="workflow-title"><Activity aria-hidden="true" /> Processing workflow</h2></CardTitle>
                <CardDescription id="workflow-summary">Upload an image to measure each stage.</CardDescription>
              </div>
              <div className="workflow-total"><span>Total elapsed</span><strong id="workflow-total">—</strong></div>
            </CardHeader>
            <CardContent>
              <ol id="workflow-steps" aria-label="Processing stages and duration" />
            </CardContent>
          </Card>
        </div>
        <footer className="site-footer">
          <span>Splat Studio</span>
          <span>Monocular 3D Gaussian Splatting workbench</span>
        </footer>
      </main>
    </>
  );
}

createRoot(document.getElementById("root")).render(<Dashboard />);
