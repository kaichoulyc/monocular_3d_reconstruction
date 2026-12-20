function rotateByInvQuat(v, q) {
  // Rotate vector v by conjugate(q) so world axes align with camera view.
  const qx = -q[0];
  const qy = -q[1];
  const qz = -q[2];
  const qw = q[3];
  const ix = qw * v[0] + qy * v[2] - qz * v[1];
  const iy = qw * v[1] + qz * v[0] - qx * v[2];
  const iz = qw * v[2] + qx * v[1] - qy * v[0];
  const iw = -qx * v[0] - qy * v[1] - qz * v[2];
  return [
    ix * qw + iw * -qx + iy * -qz - iz * -qy,
    iy * qw + iw * -qy + iz * -qx - ix * -qz,
    iz * qw + iw * -qz + ix * -qy - iy * -qx,
  ];
}

const AXES = [
  { id: "side", label: "X", color: "#ef4444", dir: [1, 0, 0] },
  { id: "top", label: "Y", color: "#22c55e", dir: [0, 1, 0] },
  { id: "front", label: "Z", color: "#3b82f6", dir: [0, 0, 1] },
];

export function AxisGizmo({ orientation = [0, 0, 0, 1], onPreset }) {
  const projected = AXES.map((axis) => {
    const r = rotateByInvQuat(axis.dir, orientation);
    return {
      ...axis,
      x: 28 + r[0] * 18,
      y: 28 - r[1] * 18,
      z: r[2],
    };
  }).sort((a, b) => a.z - b.z);

  return (
    <div
      className="studio-glass-pill pointer-events-auto flex flex-col items-center rounded-lg p-1"
      aria-label="Camera orientation gizmo"
    >
      <svg width="56" height="56" viewBox="0 0 56 56" className="block">
        {projected.map((axis) => (
          <g
            key={axis.id}
            onClick={() => onPreset?.(axis.id)}
            style={{ cursor: "pointer" }}
          >
            <title>Snap to {axis.id} view</title>
            <line
              x1="28"
              y1="28"
              x2={axis.x}
              y2={axis.y}
              stroke={axis.color}
              strokeWidth="1.75"
              strokeLinecap="round"
              opacity={axis.z < 0 ? 0.55 : 0.95}
            />
            <circle
              cx={axis.x}
              cy={axis.y}
              r="6.5"
              fill={axis.color}
              opacity={axis.z < 0 ? 0.65 : 1}
            />
            <text
              x={axis.x}
              y={axis.y + 3}
              textAnchor="middle"
              fontSize="7.5"
              fontWeight="700"
              fill="#ffffff"
              style={{ pointerEvents: "none" }}
            >
              {axis.label}
            </text>
          </g>
        ))}
        <circle cx="28" cy="28" r="2.2" fill="var(--studio-text)" opacity="0.7" />
      </svg>
    </div>
  );
}
