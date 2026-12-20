import {
  Aperture,
  Box,
  Brush,
  Image as ImageIcon,
  Keyboard,
  Layers3,
  Maximize2,
  Minimize2,
  Moon,
  Palette,
  PanelLeft,
  PanelRight,
  Sun,
} from "lucide-react";
import { ACCENT_PRESETS } from "@/lib/theme";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";

function IconBtn({ label, active, onClick, children }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button
          type="button"
          onClick={onClick}
          aria-label={label}
          aria-pressed={active}
          className="inline-flex size-7 items-center justify-center rounded-md border border-transparent text-[var(--studio-muted)] transition-colors hover:bg-[var(--studio-elevated)] hover:text-[var(--studio-text)] aria-pressed:border-[var(--accent-border)] aria-pressed:bg-[var(--accent-soft)] aria-pressed:text-[var(--accent)]"
        >
          {children}
        </button>
      </TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  );
}

export function TopBar({ studio }) {
  const {
    dark,
    accent,
    toggleTheme,
    selectAccent,
    leftDockOpen,
    rightInspectorOpen,
    toggleLeftDock,
    toggleRightInspector,
    zenMode,
    toggleZenMode,
    setShortcutsOpen,
    server,
    currentSource,
    viewTab,
    switchViewTab,
  } = studio;

  const canPhoto = Boolean(currentSource?.url && currentSource?.kind !== "splat");
  const canMask = currentSource?.phase === "awaiting_mask";
  const canScene = Boolean(currentSource?.hasScene);
  const canHybrid = Boolean(currentSource?.hasHybrid);

  const tabs = [
    { id: "photo", label: "Photo", icon: ImageIcon, enabled: canPhoto, key: "1" },
    { id: "mask", label: "Mask", icon: Brush, enabled: canMask, key: "2" },
    { id: "scene", label: "3D Splat", icon: Box, enabled: canScene, key: "3" },
    { id: "hybrid", label: "Hybrid 3D", icon: Layers3, enabled: canHybrid, key: "4" },
  ];

  const runtimeLabel = !server.checked
    ? "Checking"
    : server.standalone
      ? "Standalone"
      : !server.ready
        ? "Offline"
        : server.device
          ? server.device.toUpperCase()
          : "READY";

  const runtimeOk = server.ready || server.standalone;

  return (
    <header className="studio-topbar">
      {/* Left: Brand & left dock toggle */}
      <div className="flex min-w-0 items-center gap-2">
        <IconBtn
          label={leftDockOpen ? "Hide sources ([)" : "Show sources ([)"}
          active={leftDockOpen}
          onClick={toggleLeftDock}
        >
          <PanelLeft className="size-4" />
        </IconBtn>
        <div className="flex items-center gap-2">
          <span
            className="grid size-6 shrink-0 place-items-center rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
            aria-hidden="true"
          >
            <Aperture className="size-3.5" />
          </span>
          <span className="hidden text-[13px] font-semibold tracking-tight sm:inline">
            Splat Studio
          </span>
        </div>
        {currentSource?.name && (
          <span
            className="hidden max-w-[180px] truncate rounded border border-[var(--studio-border)] bg-[var(--studio-bg)] px-2 py-0.5 text-[11px] text-[var(--studio-muted)] lg:inline"
            title={currentSource.name}
          >
            {currentSource.name}
          </span>
        )}
      </div>

      {/* Center: Unified View Mode Switcher */}
      <nav aria-label="Viewport mode" className="seg-track">
        {tabs.map((tab) => {
          const Icon = tab.icon;
          const active = viewTab === tab.id;
          return (
            <button
              key={tab.id}
              id={`view-${tab.id}`}
              type="button"
              className="seg-btn"
              data-active={active}
              disabled={!tab.enabled}
              aria-pressed={active}
              title={`${tab.label} (${tab.key})`}
              onClick={() => switchViewTab(tab.id)}
            >
              <Icon className="size-3.5" aria-hidden="true" />
              <span className="hidden md:inline">{tab.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Right: Runtime status, Zen, Shortcuts, Accent/Theme, Right dock */}
      <div className="flex items-center gap-1.5">
        <div
          id="runtime"
          role="status"
          data-ready={runtimeOk}
          className="hidden h-6 items-center gap-1.5 rounded-full border border-[var(--studio-border)] bg-[var(--studio-bg)] px-2.5 text-[10.5px] font-medium tracking-wide text-[var(--studio-muted)] sm:inline-flex"
        >
          <span
            className="size-1.5 rounded-full"
            style={{
              background: runtimeOk ? "var(--signal-ok)" : "var(--studio-muted)",
            }}
          />
          <span className="font-mono-num" id="runtime-text">
            {runtimeLabel}
          </span>
        </div>

        <IconBtn
          label={zenMode ? "Exit Zen mode (Z)" : "Zen mode (Z)"}
          active={zenMode}
          onClick={toggleZenMode}
        >
          {zenMode ? (
            <Minimize2 className="size-3.5" />
          ) : (
            <Maximize2 className="size-3.5" />
          )}
        </IconBtn>

        <IconBtn
          label="Keyboard shortcuts (?)"
          active={false}
          onClick={() => setShortcutsOpen(true)}
        >
          <Keyboard className="size-3.5" />
        </IconBtn>

        <Popover>
          <PopoverTrigger asChild>
            <button
              type="button"
              aria-label="Appearance and accent color"
              title="Appearance and accent color"
              className="inline-flex size-7 items-center justify-center rounded-md border border-transparent text-[var(--studio-muted)] transition-colors hover:bg-[var(--studio-elevated)] hover:text-[var(--studio-text)]"
            >
              <Palette className="size-3.5" />
            </button>
          </PopoverTrigger>
          <PopoverContent align="end" className="w-64">
            <div className="space-y-3">
              <div>
                <div className="dock-label mb-2">Accent Color</div>
                <div className="grid grid-cols-2 gap-1.5">
                  {ACCENT_PRESETS.map((preset) => {
                    const isSelected = accent === preset.key;
                    const swatchColor = dark ? preset.hex : preset.lightHex;
                    return (
                      <button
                        key={preset.key}
                        type="button"
                        onClick={() => selectAccent(preset.key)}
                        aria-pressed={isSelected}
                        className="flex items-center gap-2 rounded-md border px-2 py-1.5 text-[11px] font-medium transition-colors"
                        style={{
                          borderColor: isSelected
                            ? "var(--accent-border)"
                            : "var(--studio-border)",
                          background: isSelected
                            ? "var(--accent-soft)"
                            : "var(--studio-elevated)",
                          color: "var(--studio-text)",
                        }}
                      >
                        <span
                          className="size-3 shrink-0 rounded-full ring-1 ring-black/20"
                          style={{ background: swatchColor }}
                        />
                        <span className="whitespace-nowrap">
                          {preset.label.split(" ")[1]}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
              <div className="flex items-center justify-between border-t border-[var(--studio-border)] pt-2.5">
                <span className="text-[11.5px] font-medium text-[var(--studio-muted)]">
                  Surface
                </span>
                <button
                  type="button"
                  onClick={toggleTheme}
                  className="inline-flex items-center gap-1.5 rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] px-2.5 py-1 text-[11px] font-medium text-[var(--studio-text)] hover:border-[var(--studio-border-strong)]"
                >
                  {dark ? (
                    <>
                      <Moon className="size-3" /> Dark
                    </>
                  ) : (
                    <>
                      <Sun className="size-3" /> Light
                    </>
                  )}
                </button>
              </div>
            </div>
          </PopoverContent>
        </Popover>

        <IconBtn
          label={
            rightInspectorOpen ? "Hide inspector (])" : "Show inspector (])"
          }
          active={rightInspectorOpen}
          onClick={toggleRightInspector}
        >
          <PanelRight className="size-4" />
        </IconBtn>
      </div>
    </header>
  );
}
