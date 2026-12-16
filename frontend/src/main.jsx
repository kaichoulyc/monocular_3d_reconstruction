import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { Activity, ArrowDownToLine, ArrowUpRight, Box, Cpu, Focus, Image, Layers3, Maximize2, Moon, RotateCcw, Smartphone, Sun, Trash2, Upload, ZoomIn, ZoomOut } from "lucide-react";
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
  document.dispatchEvent(new CustomEvent("sharp:source-action", { detail: { action, id } }));
}

function Dashboard() {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"));
  const [view, setView] = useState({ mode: "photo", sceneReady: false });
  const [progress, setProgress] = useState(undefined);
  const [sources, setSources] = useState({ selected: "example", photos: [], exampleAvailable: false });

  useEffect(() => {
    const listener = (event) => setView(event.detail);
    const progressListener = (event) => setProgress(event.detail.value);
    document.addEventListener("sharp:view", listener);
    document.addEventListener("sharp:progress", progressListener);
    const sourcesListener = (event) => setSources(event.detail);
    document.addEventListener("sharp:sources", sourcesListener);
    import("../../web/app.js").catch((error) => {
      console.error(error);
      const notice = document.getElementById("notice");
      notice.textContent = "Unable to start the studio. Reload the page to retry.";
      document.getElementById("notice-panel").hidden = false;
    });
    return () => {
      document.removeEventListener("sharp:view", listener);
      document.removeEventListener("sharp:progress", progressListener);
      document.removeEventListener("sharp:sources", sourcesListener);
    };
  }, []);

  function toggleTheme() {
    const next = !dark;
    document.documentElement.classList.toggle("dark", next);
    try { localStorage.setItem("sharp-theme", next ? "dark" : "light"); } catch { /* storage can be disabled */ }
    setDark(next);
  }

  return (
    <>
      <header className="topbar">
        <div className="shell top-inner">
          <a className="brand" href="/">
            <span className="brand-icon"><Focus aria-hidden="true" /></span>
            <span><span className="brand-label">Spatial imaging</span><strong>SHARP Studio</strong></span>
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
        <h1 className="sr-only">SHARP Studio photo to 3D</h1>
        <div className="workspace">
          <Card className="source-card" role="region" aria-labelledby="source-title">
            <CardHeader>
              <CardTitle><h2 className="section-title" id="source-title"><Image aria-hidden="true" /> Source</h2></CardTitle>
              <CardDescription>Turn a photo into a spatial scene.</CardDescription>
            </CardHeader>
            <CardContent className="source-content">
              <FieldGroup>
                <Field>
                  <FieldDescription id="drop-caption">JPEG, PNG or WebP · up to 20 MB each</FieldDescription>
                  <div className="drop-target" id="drop">
                    <input id="file" type="file" accept="image/jpeg,image/png,image/webp" aria-describedby="drop-caption" multiple hidden />
                    <Button id="upload" variant="outline" className="w-full" type="button" onClick={() => document.getElementById("file").click()}>
                      <Upload data-icon="inline-start" aria-hidden="true" /> Upload images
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
                      <img src={item.url} alt="" width="54" height="36" loading="lazy" />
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
              <Separator />
              <Button id="generate" className="w-full" type="button" disabled>
                <Layers3 data-icon="inline-start" aria-hidden="true" /> Generate scene
              </Button>
              <Button variant="outline" className="w-full" asChild>
                <a id="download-scene" hidden download><ArrowDownToLine data-icon="inline-start" aria-hidden="true" /> Download preview (.splat)</a>
              </Button>
              <Button id="download-ply" variant="outline" className="w-full" type="button" hidden>
                <ArrowDownToLine data-icon="inline-start" aria-hidden="true" /><span id="download-ply-label">Download PLY</span>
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
              <ToggleGroup type="single" value={view.mode} aria-label="Preview mode" variant="outline" size="sm">
                <ToggleGroupItem id="view-photo" value="photo">Photo</ToggleGroupItem>
                <ToggleGroupItem id="view-scene" value="scene" disabled={!view.sceneReady}>3D scene</ToggleGroupItem>
              </ToggleGroup>
            </CardHeader>
            <CardContent className="preview-content">
              <figure id="stage">
                <div className="scene-frame">
                  <img id="photo" src={sample} alt="NASA astronaut Eileen Collins" width="512" height="512" fetchPriority="high" />
                  <canvas id="canvas" aria-label="Interactive 3D scene. Use arrows to look around, plus or minus to zoom, and Shift plus drag to pan." tabIndex={0} hidden />
                </div>
                <Badge id="view-tag" className="view-tag" variant="secondary">Example photo</Badge>
              </figure>
            </CardContent>
            <CardFooter className="preview-footer">
              <p id="scene-help" role="status">Upload a photo or open the example.</p>
              <div className="preview-actions">
                <div id="zoom-controls" className="zoom-controls" role="group" aria-label="Zoom controls" hidden>
                  <Button id="zoom-out" variant="outline" size="sm" type="button" aria-label="Zoom out" title="Zoom out"><ZoomOut aria-hidden="true" /></Button>
                  <Button id="zoom-reset" variant="outline" size="sm" type="button" aria-label="Reset zoom to 100%" title="Reset zoom to 100%">100%</Button>
                  <Button id="zoom-in" variant="outline" size="sm" type="button" aria-label="Zoom in" title="Zoom in"><ZoomIn aria-hidden="true" /></Button>
                </div>
                <Button id="phone-motion" variant="outline" size="sm" type="button" aria-pressed="false" hidden><Smartphone data-icon="inline-start" aria-hidden="true" /> Phone motion</Button>
                <Button id="reset" variant="outline" size="sm" type="button" hidden><RotateCcw data-icon="inline-start" aria-hidden="true" /> Reset view</Button>
                <Button id="expand" variant="ghost" size="icon" type="button" aria-label="Expand preview" title="Expand preview" hidden><Maximize2 aria-hidden="true" /></Button>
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
                <dl id="processor-rknn" hidden>
                  <div><dt>Depth encoders</dt><dd><Badge variant="secondary">FP16 NPU</Badge></dd></div>
                  <div><dt>Scene decoder</dt><dd><Badge variant="secondary">FP32 CPU</Badge></dd></div>
                </dl>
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
          <span>SHARP photo-to-3D workbench</span>
          <a href="https://github.com/apple-aiml-research/ml-sharp">Apple SHARP research <ArrowUpRight aria-hidden="true" /></a>
        </footer>
      </main>
    </>
  );
}

createRoot(document.getElementById("root")).render(<Dashboard />);
