import type { ApplicationsData, OverviewData } from "../types";

interface OfficiatingValueProps {
  apps: ApplicationsData;
  overview: OverviewData;
}

const TYPE_LABELS: Record<string, string> = {
  drive: "Drive Contact",
  on_ball_screen: "On-Ball Screen",
  post_boxout: "Post / Box-Out",
  handcheck_bump: "Hand-Check Bump",
  body_bump: "Body Bump",
  off_ball_screen: "Off-Ball Screen",
  general: "General",
};

const ZONE_LABELS: Record<string, string> = {
  lower_body: "Lower Body (Hip / Knee)",
  torso_torso: "Torso ↔ Torso",
  arm_torso: "Arm ↔ Torso",
};

const TREAT_LABELS: Record<string, string> = {
  has_drive: "Contested Drive Contact",
  has_on_ball_screen: "On-Ball Screen Contact",
  has_screen: "Any Screen Contact",
  has_boxout: "Post / Box-Out Contact",
  has_contact: "Any Physical Contact",
};

function HorizontalRateBars({
  title,
  rows,
  maxRate = 0.14,
  accent = "#C4452B",
}: {
  title: string;
  rows: { label: string; rate: number; n: number; whistles: number }[];
  maxRate?: number;
  accent?: string;
}) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 9 }}>
      <div className="mono" style={{ fontSize: 11, textTransform: "uppercase", color: "var(--ink-secondary)", fontWeight: 600 }}>
        {title}
      </div>
      {rows.map((r) => {
        const wPct = Math.min(100, (r.rate / maxRate) * 100);
        return (
          <div key={r.label}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, marginBottom: 3 }}>
              <span style={{ fontWeight: 600 }}>{r.label}</span>
              <span className="mono" style={{ color: "var(--ink-secondary)" }}>
                <strong style={{ color: "var(--ink-primary)" }}>{(r.rate * 100).toFixed(2)}%</strong> ({r.whistles}/{r.n})
              </span>
            </div>
            <div style={{ height: 9, background: "#EBE6DC", borderRadius: 1, overflow: "hidden" }}>
              <div style={{ width: `${wPct}%`, height: "100%", background: accent }} />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function OfficiatingValue({ apps, overview }: OfficiatingValueProps) {
  const { referee, load, possessionValue } = apps;

  const byTypeRows = [...referee.byType]
    .filter((r) => r.n >= 20)
    .sort((a, b) => b.whistle_rate - a.whistle_rate)
    .map((r) => ({
      label: TYPE_LABELS[r.contact_type ?? ""] ?? String(r.contact_type),
      rate: r.whistle_rate,
      n: r.n,
      whistles: r.whistles,
    }));

  const byClosingRows = referee.byClosingQuartile.map((r) => ({
    label: String(r.closing_quartile ?? ""),
    rate: r.whistle_rate,
    n: r.n,
    whistles: r.whistles,
  }));

  const byContextRows = [
    ...referee.byOnBall
      .sort((a, b) => Number(b.is_on_ball) - Number(a.is_on_ball))
      .map((r) => ({
        label: r.is_on_ball ? "On-Ball (< 4.5 ft to ball)" : "Off-Ball (> 4.5 ft)",
        rate: r.whistle_rate,
        n: r.n,
        whistles: r.whistles,
      })),
    ...referee.byZone
      .sort((a, b) => b.whistle_rate - a.whistle_rate)
      .map((r) => ({
        label: ZONE_LABELS[r.dominant_zone ?? ""] ?? String(r.dominant_zone),
        rate: r.whistle_rate,
        n: r.n,
        whistles: r.whistles,
      })),
  ];

  // Forest plot rows
  const treatKeys = ["has_drive", "has_on_ball_screen", "has_screen", "has_boxout", "has_contact"].filter(
    (k) => k in possessionValue.treatments
  );
  const fw = 680;
  const fh = 220;
  const fpL = 185;
  const fpR = 30;
  const fpW = fw - fpL - fpR;
  const fxMin = -0.38;
  const fxMax = 0.32;
  const fxPx = (v: number) => fpL + ((v - fxMin) / (fxMax - fxMin)) * fpW;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      {/* 1. Officiating Consistency */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              94.1% of physical episodes go uncalled — whistles concentrate on drives, lower-body collisions, and top closing speeds
            </h2>
            <p className="panel-deck">
              Across {referee.overall.n.toLocaleString()} detected episodes, {referee.overall.whistles} coincided
              with a personal foul within ±1.5 s and overlapping player IDs (on-ball fouls called 4.0× more often than off-ball).
            </p>
          </div>
          <span className="tag amber">Foul Recall {(overview.headline.foulRecall * 100).toFixed(1)}%</span>
        </div>

        <div className="three-col" style={{ gap: 22 }}>
          <HorizontalRateBars title="By Tactical Context" rows={byTypeRows} maxRate={0.13} accent="#C4452B" />
          <HorizontalRateBars title="By Pre-Contact Closing Speed" rows={byClosingRows} maxRate={0.13} accent="#1D4E89" />
          <HorizontalRateBars title="By Ball Proximity & 3D Zone" rows={byContextRows} maxRate={0.13} accent="#B45309" />
        </div>
      </section>

      {/* 2. Possession Value */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              Possession value ({possessionValue.totalPossessions.toLocaleString()} possessions · {possessionValue.meanPPP.toFixed(3)} PPP)
            </h2>
            <p className="panel-deck">
              Stratified matching (period × offense team) and team fixed-effects OLS (HC1 SE) comparing
              possessions with vs. without each contact type. Contested drives associate with −0.14 to −0.18 PPP
              (95% CI below zero), while screens remain statistically indistinguishable from zero on 10 games.
            </p>
          </div>
          <span className="tag navy">True Score-Diff PPP</span>
        </div>

        <div className="two-col" style={{ alignItems: "center" }}>
          <div>
            <svg
              viewBox={`0 0 ${fw} ${fh}`}
              style={{
                width: "100%",
                height: "auto",
                display: "block",
                background: "#FAF8F4",
                border: "1px solid var(--border-hairline)",
                borderRadius: 2,
              }}
            >
              {/* Zero vertical line */}
              <line x1={fxPx(0)} x2={fxPx(0)} y1={16} y2={fh - 28} stroke="#141618" strokeDasharray="3,3" strokeWidth={1.3} />
              {[-0.3, -0.15, 0, 0.15, 0.3].map((tk) => (
                <g key={tk}>
                  <line x1={fxPx(tk)} x2={fxPx(tk)} y1={16} y2={fh - 28} stroke="#E7E2D8" />
                  <text x={fxPx(tk)} y={fh - 10} fontSize={10} textAnchor="middle" fontFamily="IBM Plex Mono" fill="#585E66">
                    {tk > 0 ? `+${tk.toFixed(2)}` : tk.toFixed(2)}
                  </text>
                </g>
              ))}

              {treatKeys.map((tk, i) => {
                const tr = possessionValue.treatments[tk];
                const y = 34 + i * 34;
                const m = tr.matched;
                const pl = tr.placebo;
                return (
                  <g key={tk}>
                    <text x={12} y={y + 4} fontSize={11.5} fontWeight={600} fill="#141618">
                      {TREAT_LABELS[tk] ?? tk}
                    </text>
                    {/* Placebo diamond & CI (light gray) */}
                    {pl.ci_low != null && pl.ci_high != null && pl.ate != null && (
                      <>
                        <line
                          x1={fxPx(pl.ci_low)}
                          x2={fxPx(pl.ci_high)}
                          y1={y + 8}
                          y2={y + 8}
                          stroke="#A6A095"
                          strokeWidth={1.5}
                        />
                        <circle cx={fxPx(pl.ate)} cy={y + 8} r={3} fill="#A6A095" />
                      </>
                    )}
                    {/* Matched ATT & 95% CI */}
                    {m.ci_low != null && m.ci_high != null && m.ate != null && (
                      <>
                        <line
                          x1={fxPx(m.ci_low)}
                          x2={fxPx(m.ci_high)}
                          y1={y - 2}
                          y2={y - 2}
                          stroke="#C4452B"
                          strokeWidth={2.4}
                        />
                        <circle cx={fxPx(m.ate)} cy={y - 2} r={4.5} fill="#C4452B" />
                      </>
                    )}
                  </g>
                );
              })}
            </svg>
            <div className="mono" style={{ fontSize: 11, color: "var(--ink-secondary)", marginTop: 6 }}>
              Terracotta: Matched ATT (95% Bootstrap CI) · Gray: Within-Period Placebo Shuffle
            </div>
          </div>

          <div className="data-table-wrap">
            <table className="editorial-table">
              <thead>
                <tr>
                  <th>Treatment</th>
                  <th className="num">Share</th>
                  <th className="num">PPP (Yes / No)</th>
                  <th className="num">Matched ATT</th>
                  <th className="num">FE OLS Coef</th>
                  <th className="num">Placebo</th>
                </tr>
              </thead>
              <tbody>
                {treatKeys.map((tk) => {
                  const tr = possessionValue.treatments[tk];
                  return (
                    <tr key={tk}>
                      <td style={{ fontWeight: 600 }}>{TREAT_LABELS[tk] ?? tk}</td>
                      <td className="num">{(tr.share * 100).toFixed(1)}%</td>
                      <td className="num">
                        {tr.pppTreated?.toFixed(2) ?? "—"} / {tr.pppControl?.toFixed(2) ?? "—"}
                      </td>
                      <td className="num" style={{ fontWeight: 600 }}>
                        {tr.matched.ate != null ? `${tr.matched.ate > 0 ? "+" : ""}${tr.matched.ate.toFixed(3)}` : "—"}
                      </td>
                      <td className="num">
                        {tr.fe.coef_treatment != null
                          ? `${tr.fe.coef_treatment > 0 ? "+" : ""}${tr.fe.coef_treatment.toFixed(3)}`
                          : "—"}
                      </td>
                      <td className="num" style={{ color: "var(--ink-secondary)" }}>
                        {tr.placebo.ate != null ? `${tr.placebo.ate > 0 ? "+" : ""}${tr.placebo.ate.toFixed(3)}` : "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* 3. Positional Kinematic Load */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Kinematic Load Proxies by Positional Group (30 Hz Savitzky–Golay)</h2>
            <p className="panel-deck">
              Contact-window planar acceleration magnitude (|a| in ft/s²) and integrated impulse proxy (ft/s).
              Top-decile high-impact threshold across 10 games starts at{" "}
              <span className="mono">{load.highImpactThreshold.toFixed(1)} ft/s²</span>. Not a clinical G-force or injury diagnosis.
            </p>
          </div>
        </div>

        <div className="three-col">
          {load.byPositionGroup.map((pg) => (
            <div key={pg.positionGroup} style={{ background: "var(--bg-subtle)", padding: "12px 14px", borderRadius: 2 }}>
              <div className="mono" style={{ fontSize: 11, color: "var(--ink-secondary)" }}>
                POSITION {pg.positionGroup} · {pg.nPlayers} PLAYERS
              </div>
              <div className="mono" style={{ fontSize: 21, fontWeight: 600, marginTop: 4 }}>
                {pg.medianImpulsePer100.toFixed(2)}{" "}
                <span style={{ fontSize: 12, fontWeight: 400, color: "var(--ink-secondary)" }}>
                  impulse / 100f
                </span>
              </div>
              <div className="mono" style={{ fontSize: 12, color: "var(--ink-secondary)", marginTop: 4 }}>
                Median Rate: {pg.medianContactsPer100.toFixed(2)} / 100f · Peak |a|: {pg.medianPeakAccel?.toFixed(1) ?? "—"} ft/s²
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
