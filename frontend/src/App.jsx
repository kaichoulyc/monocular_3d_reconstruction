import { useEffect } from "react";
import { TooltipProvider } from "@/components/ui/tooltip";
import { LeftDock } from "@/components/studio/LeftDock";
import { RightInspector } from "@/components/studio/RightInspector";
import { ShortcutsDialog } from "@/components/studio/ShortcutsDialog";
import { TelemetryBar } from "@/components/studio/TelemetryBar";
import { TopBar } from "@/components/studio/TopBar";
import { ViewportStage } from "@/components/studio/ViewportStage";
import { useStudioStore } from "@/state/useStudioStore";

function isEditableTarget(target) {
  if (!target || typeof target.tagName !== "string") return false;
  const tag = target.tagName.toLowerCase();
  return (
    tag === "input" ||
    tag === "textarea" ||
    tag === "select" ||
    Boolean(target.isContentEditable)
  );
}

export function App() {
  const studio = useStudioStore();

  useEffect(() => {
    const onKeyDown = (evt) => {
      if (
        evt.defaultPrevented ||
        isEditableTarget(evt.target) ||
        evt.ctrlKey ||
        evt.metaKey ||
        evt.altKey
      ) {
        return;
      }
      const key = evt.key.toLowerCase();
      if (evt.key === "?") {
        evt.preventDefault();
        studio.setShortcutsOpen((v) => !v);
      } else if (key === "z") {
        evt.preventDefault();
        studio.toggleZenMode();
      } else if (evt.key === "[") {
        evt.preventDefault();
        studio.toggleLeftDock();
      } else if (evt.key === "]") {
        evt.preventDefault();
        studio.toggleRightInspector();
      } else if (evt.key === "1") {
        studio.switchViewTab("photo");
      } else if (evt.key === "2") {
        studio.switchViewTab("mask");
      } else if (evt.key === "3") {
        studio.switchViewTab("scene");
      } else if (evt.key === "4") {
        studio.switchViewTab("hybrid");
      } else if (key === "r") {
        studio.resetView();
      } else if (key === "c") {
        studio.setCompareOpacity((v) => (v > 0 ? 0 : 0.5));
      } else if (evt.key === "Enter" && studio.viewTab === "mask" && studio.maskUi.hasSamPreview) {
        evt.preventDefault();
        studio.maskAction("samApply");
      } else if (evt.key === "Escape") {
        const hasOverlay = document.querySelector(
          '[data-slot="popover-content"][data-state="open"], [data-slot="dialog-content"][data-state="open"]',
        );
        if (hasOverlay) return;
        if (studio.zenMode) studio.setZenMode(false);
        else if (studio.viewTab === "mask" && studio.maskUi.hasSamPreview) {
          studio.maskAction("samClear");
        } else if (studio.viewTab === "hybrid" && studio.hybridState.selectedObjectId) {
          studio.hybridActions.selectObject(null);
        }
      } else if (studio.viewTab === "hybrid") {
        const selId = studio.hybridState.selectedObjectId;
        if (key === "w") {
          studio.hybridActions.setWireframe(!studio.hybridState.wireframe);
        } else if (key === "f" && selId) {
          studio.hybridActions.focusObject(selId);
        } else if (key === "m" && selId) {
          studio.hybridActions.setObjectDisplay(selId, "mesh");
        } else if (key === "s" && selId) {
          studio.hybridActions.setObjectDisplay(selId, "splat");
        } else if (key === "h" && selId) {
          studio.hybridActions.setObjectDisplay(selId, "off");
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [studio]);

  return (
    <TooltipProvider>
      <div className="studio-shell">
        <TopBar studio={studio} />
        <main className="studio-workspace">
          <LeftDock studio={studio} />
          <ViewportStage studio={studio} />
          <RightInspector studio={studio} />
        </main>
        <TelemetryBar studio={studio} />
        <ShortcutsDialog
          open={studio.shortcutsOpen}
          onOpenChange={studio.setShortcutsOpen}
        />
      </div>
    </TooltipProvider>
  );
}
