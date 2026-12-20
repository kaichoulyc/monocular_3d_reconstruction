import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";

const SHORTCUT_GROUPS = [
  {
    title: "Workspace",
    items: [
      ["1 – 4", "Switch view: Photo / Mask / 3D Splat / Hybrid 3D"],
      ["Z", "Toggle Zen mode (hide all chrome)"],
      ["[ / ]", "Toggle Left dock / Right inspector"],
      ["?", "Open keyboard shortcuts"],
      ["Esc", "Exit Zen mode or clear 3D selection"],
    ],
  },
  {
    title: "3D Viewport",
    items: [
      ["R", "Reset camera view"],
      ["C", "Toggle 50% Original Photo Compare overlay"],
      ["Shift + Drag", "Pan camera (or right / middle drag)"],
      ["Scroll", "Zoom / Dolly"],
    ],
  },
  {
    title: "Hybrid 3D Review",
    items: [
      ["Click", "Select object in 3D viewport"],
      ["F", "Smooth fly-to selected object"],
      ["W", "Toggle mesh wireframe"],
      ["M / S / H", "Switch selected object to Mesh / Splat / Off"],
    ],
  },
];

export function ShortcutsDialog({ open, onOpenChange }) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Keyboard Shortcuts</DialogTitle>
          <DialogDescription>
            Fast controls across 3D Splat, Mask Editor, and Hybrid 3D Review.
          </DialogDescription>
        </DialogHeader>
        <div className="space-y-4">
          {SHORTCUT_GROUPS.map((group) => (
            <div key={group.title}>
              <div className="dock-label mb-2">{group.title}</div>
              <ul className="space-y-1.5">
                {group.items.map(([keys, desc]) => (
                  <li
                    key={keys}
                    className="flex items-center justify-between gap-4 rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] px-2.5 py-1.5 text-[11.5px]"
                  >
                    <span className="text-[var(--studio-muted)]">{desc}</span>
                    <kbd className="font-mono-num shrink-0 rounded border border-[var(--studio-border-strong)] bg-[var(--studio-bg)] px-1.5 py-0.5 text-[10.5px] font-medium text-[var(--studio-text)]">
                      {keys}
                    </kbd>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </DialogContent>
    </Dialog>
  );
}
