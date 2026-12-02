import { useMemo, useState } from "react";
import type { ThemeSpec } from "../theme";
import type { HistogramData, SweepCell, ThresholdLabData } from "../types";

interface DetectorLabProps {
  data: ThresholdLabData;
  theme: ThemeSpec;
}

function HistogramSvg({
  title,
  unit,
  hist,
  thresh,
  direction,
  accent,
  theme,
}: {
  title: string;
  unit: string;
  hist: HistogramData;
  thresh: number;
  direction: "below" | "above";
  accent: string;
  theme: ThemeSpec;
}) {
  const W = 380;
  const H = 175;
  const padL = 36;
  const padR = 12;
  const padT = 16;
  const padB = 26;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const { edges, counts } = hist;
  const xMin = edges[0];
  const xMax = edges[edges.length - 1];
  const maxC = Math.max(1, ...counts);

  const total = counts.reduce((a, b) => a + b, 0);
  let passing = 0;
  counts.forEach((c, i) => {
    const mid = 0.5 * (edges[i] + edges[i + 1]);
    if (direction === "below" ? mid <= thresh : mid >= thresh) passing += c;
  });
  const passPct = total > 0 ? (passing / total) * 100 : 0;

  const xPx = (v: number) => padL + ((Math.max(xMin, Math.min(xMax, v)) - xMin) / (xMax - xMin)) * pw;

  return (
    <div className="panel" style={{ padding: "14px 16px" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 6 }}>
        <span style={{ fontWeight: 600, fontSize: 13.5 }}>{title}</span>
        <span className="mono" style={{ fontSize: 11.5, color: accent }}>
          {direction === "below" ? "<" : ">"} {thresh.toFixed(2)} {unit} ({passPct.toFixed(1)}%)
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block" }}>
        {counts.map((c, i) => {
          const x0 = xPx(edges[i]);
          const x1 = xPx(edges[i + 1]);
          const mid = 0.5 * (edges[i] + edges[i + 1]);
          const active = direction === "below" ? mid <= thresh : mid >= thresh;
          const bh = (c / maxC) * ph;
          return (
            <rect
              key={i}
              x={x0 + 0.5}
              y={padT + ph - bh}
              width={Math.max(1, x1 - x0 - 1)}
              height={bh}
              fill={active ? accent : theme.barMuted}
              opacity={active ? 0.85 : 0.7}
            />
          );
        })}
        <line
          x1={padL}
          x2={W - padR}
          y1={padT + ph}
          y2={padT + ph}
          stroke={theme.axisText}
          strokeWidth={1}
        />
        <line
          x1={xPx(thresh)}
          x2={xPx(thresh)}
          y1={padT}
          y2={padT + ph}
          stroke={theme.inkPrimary}
          strokeWidth={1.8}
          strokeDasharray="3,2"
        />
        {[xMin, 0.5 * (xMin + xMax), xMax].map((tk, idx) => (
          <text
            key={idx}
            x={xPx(tk)}
            y={H - 8}
            textAnchor={idx === 0 ? "start" : idx === 2 ? "end" : "middle"}
            fontSize={10}
            fontFamily="IBM Plex Mono"
            fill={theme.axisText}
          >
            {tk.toFixed(1)}
          </text>
        ))}
      </svg>
    </div>
  );
}

export function DetectorLab({ data, theme }: DetectorLabProps) {
  const bodyOpts = useMemo(() => [...new Set(data.sweepGrid.map((r) => r.body))].sort((a, b) => a - b), [data]);
  const jointOpts = useMemo(() => [...new Set(data.sweepGrid.map((r) => r.joint))].sort((a, b) => a - b), [data]);
  const speedOpts = useMemo(() => [...new Set(data.sweepGrid.map((r) => r.speed))].sort((a, b) => a - b), [data]);

  const [bodyT, setBodyT] = useState<number>(3.2);
  const [jointT, setJointT] = useState<number>(1.15);
  const [speedT, setSpeedT] = useState<number>(2.0);
  const [usePace, setUsePace] = useState<boolean>(true);
  const [heatMetric, setHeatMetric] = useState<"nContacts" | "foulRecall" | "manualF1">("manualF1");

  const activeCell: SweepCell | undefined = useMemo(() => {
    return data.sweepGrid.find(
      (r) =>
        Math.abs(r.body - bodyT) < 0.01 &&
        Math.abs(r.joint - jointT) < 0.01 &&
        Math.abs(r.speed - speedT) < 0.01 &&
        r.pace === usePace
    );
  }, [data.sweepGrid, bodyT, jointT, speedT, usePace]);

  const sliceRows = useMemo(() => {
    return data.sweepGrid.filter(
      (r) => Math.abs(r.speed - speedT) < 0.01 && r.pace === usePace
    );
  }, [data.sweepGrid, speedT, usePace]);

  const isDark = theme.id === "arena" || theme.id === "chalkboard";

  // Color scale for heatmap
  const cellColor = (cell: SweepCell | undefined) => {
    if (!cell) return theme.barTrack;
    if (heatMetric === "manualF1") {
      const t = Math.max(0, Math.min(1, (cell.manualF1 - 0.65) / 0.35));
      return isDark
        ? `rgba(56, 189, 248, ${0.12 + t * 0.52})`
        : `rgba(29, 78, 137, ${0.15 + t * 0.78})`;
    }
    if (heatMetric === "foulRecall") {
      const t = Math.max(0, Math.min(1, (cell.foulRecall - 0.5) / 0.45));
      return isDark
        ? `rgba(255, 90, 54, ${0.14 + t * 0.56})`
        : `rgba(196, 69, 43, ${0.15 + t * 0.78})`;
    }
    const maxN = Math.max(1, ...sliceRows.map((r) => r.nContacts));
    const t = cell.nContacts / maxN;
    return isDark
      ? `rgba(238, 242, 246, ${0.08 + t * 0.36})`
      : `rgba(20, 22, 24, ${0.08 + t * 0.65})`;
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      {/* 1. 2D vs 3D Ablation Table */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              3D world-space joint geometry cuts contact-frame clutter by 44% while improving manual F1
            </h2>
            <p className="panel-deck">
              Controlled ablation on game {data.sampleGameId} comparing the 2D centroid baseline against the
              signed transition-pace filter and true world-space 3D skeletal joint checks.
            </p>
          </div>
          <span className="tag navy">Sample Game {data.sampleGameId}</span>
        </div>

        <div className="data-table-wrap">
          <table className="editorial-table">
            <thead>
              <tr>
                <th>Detector Variant</th>
                <th className="num">Episodes</th>
                <th className="num">Qualifying Frames</th>
                <th className="num">Median Dur (s)</th>
                <th className="num">PBP Foul Recall</th>
                <th className="num">Whistle Rate</th>
                <th className="num">Clip Precision</th>
                <th className="num">Clip Recall</th>
                <th className="num">Clip F1</th>
              </tr>
            </thead>
            <tbody>
              {data.ablation.map((row, idx) => {
                const isBest = idx === data.ablation.length - 1;
                return (
                  <tr key={row.variant} className={isBest ? "selected-row" : ""}>
                    <td style={{ fontWeight: isBest ? 700 : 500 }}>{row.variant}</td>
                    <td className="num">{row.n_contacts.toLocaleString()}</td>
                    <td className="num">{row.total_contact_frames.toLocaleString()}</td>
                    <td className="num">{row.median_duration_s?.toFixed(3) ?? "—"}</td>
                    <td className="num">{(row.foul_recall * 100).toFixed(1)}%</td>
                    <td className="num">{(row.whistle_rate * 100).toFixed(2)}%</td>
                    <td className="num">{(row.manual_precision * 100).toFixed(1)}%</td>
                    <td className="num">{(row.manual_recall * 100).toFixed(1)}%</td>
                    <td className="num" style={{ fontWeight: 700, color: isBest ? "var(--accent-terra)" : undefined }}>
                      {row.manual_f1.toFixed(3)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* 2. Interactive Threshold Controls + Operating Point Callout */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Interactive Threshold Sandbox</h2>
            <p className="panel-deck">
              Adjust any rule threshold below to inspect where the cutoff sits in the 30 Hz distribution and
              read out the precomputed validation response across 250 parameter combinations.
            </p>
          </div>
          <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13, cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={usePace}
              onChange={(e) => setUsePace(e.target.checked)}
            />
            <span style={{ fontWeight: 600 }}>Signed Transition-Pace Filter</span>
          </label>
        </div>

        <div className="three-col" style={{ marginBottom: 16 }}>
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, marginBottom: 4 }}>
              <span style={{ fontWeight: 600 }}>Body Center Distance</span>
              <span className="mono">{bodyT.toFixed(1)} ft</span>
            </div>
            <input
              type="range"
              min={0}
              max={bodyOpts.length - 1}
              step={1}
              value={Math.max(0, bodyOpts.findIndex((v) => Math.abs(v - bodyT) < 0.01))}
              onChange={(e) => setBodyT(bodyOpts[Number(e.target.value)])}
              style={{ width: "100%" }}
            />
          </div>

          <div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, marginBottom: 4 }}>
              <span style={{ fontWeight: 600 }}>3D World Joint Distance</span>
              <span className="mono">{jointT.toFixed(2)} ft</span>
            </div>
            <input
              type="range"
              min={0}
              max={jointOpts.length - 1}
              step={1}
              value={Math.max(0, jointOpts.findIndex((v) => Math.abs(v - jointT) < 0.01))}
              onChange={(e) => setJointT(jointOpts[Number(e.target.value)])}
              style={{ width: "100%" }}
            />
          </div>

          <div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, marginBottom: 4 }}>
              <span style={{ fontWeight: 600 }}>Min Player Speed (30 Hz)</span>
              <span className="mono">{speedT.toFixed(1)} ft/s</span>
            </div>
            <input
              type="range"
              min={0}
              max={speedOpts.length - 1}
              step={1}
              value={Math.max(0, speedOpts.findIndex((v) => Math.abs(v - speedT) < 0.01))}
              onChange={(e) => setSpeedT(speedOpts[Number(e.target.value)])}
              style={{ width: "100%" }}
            />
          </div>
        </div>

        {/* Operating point metrics */}
        <div
          className="kpi-strip"
          style={{ marginBottom: 16, borderTop: "1px solid var(--border-hairline)" }}
        >
          <div className="kpi-cell">
            <div className="kpi-label">Episodes (Game {data.sampleGameId})</div>
            <div className="kpi-val">{activeCell?.nContacts.toLocaleString() ?? "—"}</div>
          </div>
          <div className="kpi-cell">
            <div className="kpi-label">Median Duration</div>
            <div className="kpi-val">
              {activeCell?.medianDurationS != null ? `${activeCell.medianDurationS.toFixed(2)} s` : "—"}
            </div>
          </div>
          <div className="kpi-cell">
            <div className="kpi-label">PBP Foul Recall</div>
            <div className="kpi-val" style={{ color: "var(--accent-navy)" }}>
              {activeCell ? `${(activeCell.foulRecall * 100).toFixed(1)}%` : "—"}
            </div>
          </div>
          <div className="kpi-cell">
            <div className="kpi-label">Manual Clip F1</div>
            <div className="kpi-val" style={{ color: "var(--accent-terra)" }}>
              {activeCell ? activeCell.manualF1.toFixed(3) : "—"}
            </div>
          </div>
          <div className="kpi-cell">
            <div className="kpi-label">Default Operating Point</div>
            <div className="kpi-val" style={{ fontSize: 14, paddingTop: 4 }}>
              3.2 ft · 1.15 ft · 2.0 ft/s
            </div>
          </div>
        </div>

        {/* Distribution Histograms */}
        <div className="three-col">
          <HistogramSvg
            title="Pairwise Body Center Distance"
            unit="ft"
            hist={data.distributions.bodyDist}
            thresh={bodyT}
            direction="below"
            accent={theme.accentSecondary}
            theme={theme}
          />
          <HistogramSvg
            title="3D World Joint Min Distance"
            unit="ft"
            hist={data.distributions.jointDist}
            thresh={jointT}
            direction="below"
            accent={theme.accentPrimary}
            theme={theme}
          />
          <HistogramSvg
            title="30 Hz Player Speed"
            unit="ft/s"
            hist={data.distributions.speed}
            thresh={speedT}
            direction="above"
            accent={theme.accentTertiary}
            theme={theme}
          />
        </div>
      </section>

      {/* 3. Sensitivity Heatmap */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              Sensitivity Surface: Body Distance × 3D Joint Distance (at Speed &gt; {speedT.toFixed(1)} ft/s)
            </h2>
            <p className="panel-deck">
              Click any cell in the grid to snap the active threshold sliders to that operating point.
            </p>
          </div>
          <select
            className="control-select"
            value={heatMetric}
            onChange={(e) => setHeatMetric(e.target.value as "nContacts" | "foulRecall" | "manualF1")}
          >
            <option value="manualF1">Metric: Manual Clip F1</option>
            <option value="foulRecall">Metric: PBP Foul Recall</option>
            <option value="nContacts">Metric: Detected Episodes</option>
          </select>
        </div>

        <div className="data-table-wrap">
          <table className="editorial-table" style={{ textAlign: "center" }}>
            <thead>
              <tr>
                <th>Body \ 3D Joint</th>
                {jointOpts.map((jt) => (
                  <th key={jt} style={{ textAlign: "center" }}>
                    {jt.toFixed(2)} ft
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {bodyOpts.map((bd) => (
                <tr key={bd}>
                  <td className="mono" style={{ fontWeight: 600, textAlign: "left" }}>
                    &lt; {bd.toFixed(1)} ft
                  </td>
                  {jointOpts.map((jt) => {
                    const cell = sliceRows.find(
                      (r) => Math.abs(r.body - bd) < 0.01 && Math.abs(r.joint - jt) < 0.01
                    );
                    const isSel = Math.abs(bd - bodyT) < 0.01 && Math.abs(jt - jointT) < 0.01;
                    const disp = !cell
                      ? "—"
                      : heatMetric === "nContacts"
                        ? cell.nContacts.toLocaleString()
                        : heatMetric === "foulRecall"
                          ? `${(cell.foulRecall * 100).toFixed(1)}%`
                          : cell.manualF1.toFixed(3);
                    return (
                      <td
                        key={jt}
                        onClick={() => {
                          setBodyT(bd);
                          setJointT(jt);
                        }}
                        className="mono"
                        style={{
                          cursor: "pointer",
                          background: cellColor(cell),
                          border: isSel ? `2px solid ${theme.inkPrimary}` : `1px solid ${theme.chartBg}`,
                          fontWeight: isSel ? 700 : 500,
                          color: isDark
                            ? theme.inkPrimary
                            : cell &&
                                ((heatMetric === "manualF1" && cell.manualF1 > 0.85) ||
                                  (heatMetric === "foulRecall" && cell.foulRecall > 0.72) ||
                                  (heatMetric === "nContacts" && cell.nContacts > 1400))
                              ? "#FFFFFF"
                              : "#141618",
                        }}
                      >
                        {disp}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
