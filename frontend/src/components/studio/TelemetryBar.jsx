import { ChevronDown, ChevronUp } from "lucide-react";

function fmtDuration(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  if (seconds < 0.1) return "<0.1s";
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  return `${Math.floor(seconds / 60)}m ${(seconds % 60).toFixed(1)}s`;
}

export function TelemetryBar({ studio }) {
  const {
    zenMode,
    notice,
    workflowSummary,
    telemetryExpanded,
    setTelemetryExpanded,
  } = studio;

  if (zenMode) return null;

  const statusText = notice.text
    ? notice.text
    : workflowSummary.total !== null
      ? `Pipeline ${fmtDuration(workflowSummary.total)}`
      : "Ready";

  return (
    <footer className="studio-telemetry">
      {telemetryExpanded && (
        <div className="border-b border-[var(--studio-border)] px-3 py-2.5">
          <div className="mb-2 flex items-center justify-between">
            <span className="dock-label">
              Processing Stages ({workflowSummary.mode === "layered" ? "Focus" : "Full Scene"})
            </span>
            <span className="font-mono-num text-[11px] font-medium text-[var(--accent)]">
              Total {fmtDuration(workflowSummary.total)}
            </span>
          </div>
          <ol className="grid grid-cols-2 gap-1.5 sm:grid-cols-4 lg:grid-cols-8">
            {workflowSummary.steps.map((step) => (
              <li
                key={step.name}
                className="flex flex-col gap-1 rounded-md border px-2 py-1.5"
                style={{
                  borderColor: step.active || step.isSlowest
                    ? "var(--accent-border)"
                    : "var(--studio-border)",
                  background: step.active || step.isSlowest
                    ? "var(--accent-soft)"
                    : "var(--studio-elevated)",
                }}
              >
                <div className="flex items-baseline justify-between gap-1 text-[10.5px]">
                  <span className="truncate text-[var(--studio-muted)]">
                    {step.label}
                  </span>
                  <span className="font-mono-num shrink-0 font-medium text-[var(--studio-text)]">
                    {fmtDuration(step.value)}
                  </span>
                </div>
                <div className="stage-meter">
                  <div
                    className="stage-meter-fill"
                    style={{ width: `${Math.round((step.share || 0) * 100)}%` }}
                  />
                </div>
              </li>
            ))}
          </ol>
        </div>
      )}

      <div className="flex h-8 items-center justify-between gap-3 px-3 text-[11px]">
        <div className="flex min-w-0 flex-1 items-center gap-2">
          <span
            id="notice"
            role="status"
            className="truncate"
            style={{
              color: notice.error ? "var(--signal-err)" : "var(--studio-muted)",
            }}
          >
            {statusText}
          </span>
        </div>

        {/* Mini proportional segment bar */}
        {workflowSummary.total !== null && (
          <div
            className="hidden h-1.5 w-36 overflow-hidden rounded-full bg-[var(--studio-control)] sm:flex"
            aria-hidden="true"
          >
            {workflowSummary.steps.map((s) => {
              if (!s.value || workflowSummary.total <= 0) return null;
              const pct = (s.value / workflowSummary.total) * 100;
              return (
                <div
                  key={s.name}
                  style={{
                    width: `${pct}%`,
                    background: s.isSlowest
                      ? "var(--accent)"
                      : s.active
                        ? "var(--signal-ok)"
                        : "var(--studio-muted)",
                    opacity: s.isSlowest ? 1 : 0.45,
                  }}
                />
              );
            })}
          </div>
        )}

        <div className="flex shrink-0 items-center gap-2.5">
          {workflowSummary.total !== null && (
            <span className="font-mono-num text-[11px] font-medium text-[var(--studio-text)]">
              {fmtDuration(workflowSummary.total)}
            </span>
          )}
          <button
            type="button"
            onClick={() => setTelemetryExpanded((prev) => !prev)}
            className="inline-flex h-5 items-center gap-1 rounded border border-[var(--studio-border)] bg-[var(--studio-elevated)] px-2 text-[10.5px] font-medium text-[var(--studio-muted)] transition-colors hover:text-[var(--studio-text)]"
          >
            <span>Stages</span>
            {telemetryExpanded ? (
              <ChevronDown className="size-3" />
            ) : (
              <ChevronUp className="size-3" />
            )}
          </button>
        </div>
      </div>
    </footer>
  );
}
