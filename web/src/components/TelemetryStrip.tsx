import type { ThemeSpec } from "../theme";
import type { FeaturedClip } from "../types";

interface TelemetryStripProps {
  clip: FeaturedClip;
  frameIdx: number;
  theme: ThemeSpec;
  onSelectFrame: (idx: number) => void;
}

export function TelemetryStrip({ clip, frameIdx, theme, onSelectFrame }: TelemetryStripProps) {
  const frames = clip.frames;
  if (frames.length < 2) return null;

  const W = 760;
  const padL = 44;
  const padR = 14;
  const plotW = W - padL - padR;

  const n = frames.length;
  const xFor = (i: number) => padL + (i / Math.max(1, n - 1)) * plotW;

  // Determine contact frame span
  const contactIndices = frames.map((f, i) => (f.inContact ? i : -1)).filter((i) => i >= 0);
  const cStart = contactIndices.length ? xFor(contactIndices[0]) : 0;
  const cEnd = contactIndices.length ? xFor(contactIndices[contactIndices.length - 1]) : 0;

  const makePath = (vals: (number | null)[], yMin: number, yMax: number, top: number, h: number) => {
    let d = "";
    for (let i = 0; i < vals.length; i++) {
      const v = vals[i];
      if (v == null || !Number.isFinite(v)) continue;
      const clamped = Math.max(yMin, Math.min(yMax, v));
      const y = top + h - ((clamped - yMin) / (yMax - yMin)) * h;
      const x = xFor(i);
      d += d === "" ? `M ${x.toFixed(1)} ${y.toFixed(1)}` : ` L ${x.toFixed(1)} ${y.toFixed(1)}`;
    }
    return d;
  };

  const yMap = (val: number, yMin: number, yMax: number, top: number, h: number) =>
    top + h - ((Math.max(yMin, Math.min(yMax, val)) - yMin) / (yMax - yMin)) * h;

  const playheadX = xFor(frameIdx);

  // Track geometry: 2 stacked tracks (Distances + Speeds/Closing)
  const H = 200;
  const t1Top = 18;
  const t1H = 72;
  const t2Top = 112;
  const t2H = 72;

  const handleClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * W;
    const ratio = Math.max(0, Math.min(1, (relX - padL) / plotW));
    onSelectFrame(Math.round(ratio * (n - 1)));
  };

  const cur = frames[Math.min(frameIdx, n - 1)];

  return (
    <div style={{ marginTop: 12 }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          fontSize: 11.5,
          color: "var(--ink-secondary)",
          marginBottom: 4,
        }}
      >
        <span className="mono">
          TELEMETRY SYNCHRONIZED TO PLAYHEAD (CLICK TRACE TO SEEK)
        </span>
        <span className="mono">
          3D Joint:{" "}
          <strong style={{ color: "var(--accent-terra)" }}>
            {cur.jointDist != null ? `${cur.jointDist.toFixed(2)} ft` : "—"}
          </strong>{" "}
          · Body:{" "}
          <strong style={{ color: "var(--accent-navy)" }}>
            {cur.bodyDist != null ? `${cur.bodyDist.toFixed(2)} ft` : "—"}
          </strong>{" "}
          · Approach:{" "}
          <strong>
            {cur.approach != null ? `${cur.approach > 0 ? "+" : ""}${cur.approach.toFixed(1)} ft/s` : "—"}
          </strong>
        </span>
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        onClick={handleClick}
        style={{
          width: "100%",
          height: "auto",
          display: "block",
          background: theme.chartBg,
          border: "1px solid var(--border-hairline)",
          borderRadius: 2,
          cursor: "crosshair",
        }}
      >
        {/* Shaded contact span */}
        {contactIndices.length > 0 && (
          <>
            <rect
              x={cStart}
              y={t1Top}
              width={Math.max(2, cEnd - cStart)}
              height={t1H}
              fill={theme.contactHaloFill}
            />
            <rect
              x={cStart}
              y={t2Top}
              width={Math.max(2, cEnd - cStart)}
              height={t2H}
              fill={theme.contactHaloFill}
            />
          </>
        )}

        {/* Track 1: Distances */}
        <text x={padL} y={12} fontSize={10} fontFamily="IBM Plex Mono" fill={theme.axisText}>
          PROXIMITY (FT) — SOLID: 3D JOINT · DASHED: BODY CENTER · RULES: 1.15 / 3.20 FT
        </text>
        {[0, 3, 6].map((tick) => {
          const y = yMap(tick, 0, 7, t1Top, t1H);
          return (
            <g key={`d-${tick}`}>
              <line x1={padL} x2={padL + plotW} y1={y} y2={y} stroke={theme.gridLine} strokeWidth={1} />
              <text x={padL - 6} y={y + 3} fontSize={9.5} textAnchor="end" fontFamily="IBM Plex Mono" fill={theme.axisText}>
                {tick}
              </text>
            </g>
          );
        })}
        {/* Threshold reference lines */}
        <line
          x1={padL}
          x2={padL + plotW}
          y1={yMap(1.15, 0, 7, t1Top, t1H)}
          y2={yMap(1.15, 0, 7, t1Top, t1H)}
          stroke={theme.accentPrimary}
          strokeDasharray="3,3"
          strokeWidth={1}
          opacity={0.75}
        />
        <line
          x1={padL}
          x2={padL + plotW}
          y1={yMap(3.2, 0, 7, t1Top, t1H)}
          y2={yMap(3.2, 0, 7, t1Top, t1H)}
          stroke={theme.accentSecondary}
          strokeDasharray="3,3"
          strokeWidth={1}
          opacity={0.65}
        />
        <path
          d={makePath(frames.map((f) => f.bodyDist), 0, 7, t1Top, t1H)}
          fill="none"
          stroke={theme.accentSecondary}
          strokeWidth={1.6}
          strokeDasharray="4,2"
        />
        <path
          d={makePath(frames.map((f) => f.jointDist), 0, 7, t1Top, t1H)}
          fill="none"
          stroke={theme.accentPrimary}
          strokeWidth={2.1}
        />

        {/* Track 2: Speeds & Approach */}
        <text x={padL} y={106} fontSize={10} fontFamily="IBM Plex Mono" fill={theme.axisText}>
          30 HZ SPEED (FT/S) — PLAYER A · PLAYER B · MUTED: CLOSING RATE
        </text>
        {[0, 10, 20].map((tick) => {
          const y = yMap(tick, -5, 22, t2Top, t2H);
          return (
            <g key={`s-${tick}`}>
              <line x1={padL} x2={padL + plotW} y1={y} y2={y} stroke={theme.gridLine} strokeWidth={1} />
              <text x={padL - 6} y={y + 3} fontSize={9.5} textAnchor="end" fontFamily="IBM Plex Mono" fill={theme.axisText}>
                {tick}
              </text>
            </g>
          );
        })}
        <path
          d={makePath(frames.map((f) => f.approach), -5, 22, t2Top, t2H)}
          fill="none"
          stroke={theme.axisText}
          strokeWidth={1.3}
        />
        <path
          d={makePath(frames.map((f) => f.speedA), -5, 22, t2Top, t2H)}
          fill="none"
          stroke={theme.accentSecondary}
          strokeWidth={1.8}
        />
        <path
          d={makePath(frames.map((f) => f.speedB), -5, 22, t2Top, t2H)}
          fill="none"
          stroke={theme.accentPrimary}
          strokeWidth={1.8}
        />

        {/* Playhead */}
        <line
          x1={playheadX}
          x2={playheadX}
          y1={t1Top - 2}
          y2={t2Top + t2H + 2}
          stroke={theme.inkPrimary}
          strokeWidth={1.6}
        />
      </svg>
    </div>
  );
}
