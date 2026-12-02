import type { OverviewData } from "../types";

export type AppTabId = "overview" | "film" | "lab" | "players" | "officiating";

interface OverviewGuideProps {
  overview: OverviewData;
  onNavigate: (tab: AppTabId) => void;
}

const TYPE_LABELS: Record<string, string> = {
  drive: "Drive Contact",
  handcheck_bump: "Hand-Check Bump",
  post_boxout: "Post / Box-Out",
  body_bump: "Body Bump",
  on_ball_screen: "On-Ball Screen",
  off_ball_screen: "Off-Ball Screen",
  general: "General (Residual)",
};

const MODULES: {
  num: string;
  id: Exclude<AppTabId, "overview">;
  title: string;
  subtitle: string;
  analyzes: string;
  keyOutputs: string;
  cta: string;
}[] = [
  {
    num: "01",
    id: "film",
    title: "Film Room",
    subtitle: "Sub-second 3D skeletal court replay",
    analyzes:
      "Inspects 36 curated contact episodes at native 30 Hz resolution across all tactical types and whistle outcomes. Overlays 11-bone skeletons for the colliding pair directly on the court with a 2.4× action zoom camera.",
    keyOutputs:
      "Synchronized 3D joint & body-center distance traces, 30 Hz speed & closing-rate curves, initiator vs. absorber Δv, and peak deceleration.",
    cta: "Open Film Room →",
  },
  {
    num: "02",
    id: "lab",
    title: "Detector Lab",
    subtitle: "2D vs. 3D ablation & threshold calibration",
    analyzes:
      "Evaluates how world-space 3D anatomical joint proximity and a signed transition-pace filter separate genuine physical collisions from side-by-side sprints or close pass-bys.",
    keyOutputs:
      "Controlled 2D-to-3D ablation scorecard (-44% clutter frames, 0.933 manual F1), 30 Hz feature histograms, and a clickable 5×5 threshold sensitivity surface.",
    cta: "Open Detector Lab →",
  },
  {
    num: "03",
    id: "players",
    title: "Players & Teams",
    subtitle: "Role-normalized player & team profiles",
    analyzes:
      "Quantifies individual physical workload (contacts & impulse per 100 tracked frames) alongside four basketball-specific skill proxies: screen effectiveness, offensive separation gained, defensive ground hold, and rebound box-out leverage.",
    keyOutputs:
      "Cleaning-the-Glass-style 0–100 percentile leaderboard for 176 verified players, interactive two-axis scatter plot, head-to-head comparison drawer, and 14-team aggregates.",
    cta: "Open Players & Teams →",
  },
  {
    num: "04",
    id: "officiating",
    title: "Officiating & Value",
    subtitle: "Whistle consistency, possession PPP & load",
    analyzes:
      "Connects detected contacts to PBP foul calls and score-differential possessions to test what referees actually call, whether physical play shifts points per possession, and how kinematic load distributes by position.",
    keyOutputs:
      "Whistle rates by tactical type, ball proximity, & closing speed (9.4% on-ball vs. 2.5% off-ball), matched/FE/placebo PPP forest plot (1,951 possessions, 1.165 PPP), and positional load cards.",
    cta: "Open Officiating & Value →",
  },
];

export function OverviewGuide({ overview, onNavigate }: OverviewGuideProps) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      {/* 1. Editorial Project Intro & Methodology */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              Project Overview: Measuring the Hidden Box Score from 30 Hz 3D Skeletal Tracking
            </h2>
            <p className="panel-deck">
              A reproducible computer-vision-to-analytics pipeline turning 29 world-space anatomical joints per
              player and NBA play-by-play logs into tactical contact telemetry.
            </p>
          </div>
          <span className="tag navy">10 Games · 2025–26 Season</span>
        </div>

        <div className="two-col" style={{ gap: 24 }}>
          <div style={{ fontSize: 13.8, color: "var(--ink-primary)", lineHeight: 1.6 }}>
            <p style={{ marginTop: 0 }}>
              Traditional basketball box scores record only the <em>outcomes</em> of physical play—personal
              fouls, rebounds, and free throws—while missing the sub-second screens, perimeter hand-checks,
              low-post box-outs, and contested drives that happen on virtually every possession.
            </p>
            <p style={{ marginBottom: 0, color: "var(--ink-secondary)" }}>
              Using 5-second pre-event skeletal tracking windows across{" "}
              <strong style={{ color: "var(--ink-primary)" }}>
                {overview.headline.gamesAnalyzed} NBA regular-season games
              </strong>{" "}
              and{" "}
              <strong style={{ color: "var(--ink-primary)" }}>
                {overview.headline.distinctPlayers} verified players
              </strong>
              , this project detects opponent body-to-body episodes in true 3D court coordinates, classifies
              their tactical context, and links every collision to referee whistles, player workload, and
              possession scoring outcomes.
            </p>
          </div>

          <div
            style={{
              background: "var(--bg-inset)",
              border: "1px solid var(--border-hairline)",
              borderRadius: 2,
              padding: "14px 16px",
              display: "flex",
              flexDirection: "column",
              gap: 8,
            }}
          >
            <div className="mono" style={{ fontSize: 11, fontWeight: 600, color: "var(--accent-terra)" }}>
              CORE PIPELINE &amp; ENGINEERING SAFEGUARDS
            </div>
            <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13, color: "var(--ink-secondary)", lineHeight: 1.55 }}>
              <li>
                <strong style={{ color: "var(--ink-primary)" }}>World-Space 3D Joints:</strong> All 29 joints
                are normalized from inches to court feet and measured across{" "}
                <span className="mono">arm→torso</span>, <span className="mono">torso→torso</span>, and{" "}
                <span className="mono">lower_body</span> zones (cutting clutter frames by 44% vs. 2D).
              </li>
              <li>
                <strong style={{ color: "var(--ink-primary)" }}>Verified 30 Hz Kinematics:</strong>{" "}
                Overlapping window duplicates are stripped prior to 5-frame Savitzky–Golay smoothing at{" "}
                <span className="mono">dt = 1/30 s</span>, paired with true 360° forward facing angles.
              </li>
              <li>
                <strong style={{ color: "var(--ink-primary)" }}>Score-Diff PBP Possessions:</strong>{" "}
                Chronological countdown alignment + <span className="mono">person1_type</span> actor resolution
                recovers <span className="mono">{overview.headline.totalPossessions.toLocaleString()}</span>{" "}
                possessions at <span className="mono">{overview.headline.meanPPP.toFixed(3)} PPP</span>.
              </li>
            </ul>
          </div>
        </div>
      </section>

      {/* 2. Dataset Summary Metrics + Data Tables */}
      <section
        className="kpi-strip"
        aria-label="Dataset summary"
        style={{ marginBottom: 0, borderTop: "1px solid var(--border-hairline)" }}
      >
        <div className="kpi-cell">
          <div className="kpi-label">Contact Episodes</div>
          <div className="kpi-val">{overview.headline.totalContacts.toLocaleString()}</div>
          <div className="kpi-note">
            {overview.headline.contactsPerGame} per game across {overview.headline.gamesAnalyzed} games
          </div>
        </div>
        <div className="kpi-cell">
          <div className="kpi-label">Median Duration</div>
          <div className="kpi-val">{overview.headline.medianDurationS.toFixed(2)} s</div>
          <div className="kpi-note">95th pct {overview.headline.p95DurationS.toFixed(2)} s · 30 Hz tracking</div>
        </div>
        <div className="kpi-cell">
          <div className="kpi-label">PBP Foul Recall</div>
          <div className="kpi-val" style={{ color: "var(--accent-navy)" }}>
            {(overview.headline.foulRecall * 100).toFixed(1)}%
          </div>
          <div className="kpi-note">Matched within ±1.5 s &amp; player overlap</div>
        </div>
        <div className="kpi-cell">
          <div className="kpi-label">Whistle Rate</div>
          <div className="kpi-val" style={{ color: "var(--accent-terra)" }}>
            {(overview.headline.whistleRate * 100).toFixed(1)}%
          </div>
          <div className="kpi-note">Share of physical contacts drawing a foul</div>
        </div>
        <div className="kpi-cell">
          <div className="kpi-label">Possessions · PPP</div>
          <div className="kpi-val">
            {overview.headline.totalPossessions.toLocaleString()} · {overview.headline.meanPPP.toFixed(3)}
          </div>
          <div className="kpi-note">{overview.headline.distinctPlayers} verified players observed</div>
        </div>
      </section>

      <div className="two-col">
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Detected Contact Mix (10 Games)</h2>
              <p className="panel-deck">
                Distribution across the {overview.headline.totalContacts.toLocaleString()} detected opponent
                contact episodes.
              </p>
            </div>
          </div>
          <div className="data-table-wrap">
            <table className="editorial-table">
              <thead>
                <tr>
                  <th>Tactical Category</th>
                  <th className="num">Episodes</th>
                  <th className="num">Share</th>
                  <th className="num">Med. Dur</th>
                  <th className="num">Whistle %</th>
                </tr>
              </thead>
              <tbody>
                {overview.contactTypeMix.map((row) => (
                  <tr key={row.type}>
                    <td style={{ fontWeight: 600 }}>{TYPE_LABELS[row.type] ?? row.type}</td>
                    <td className="num">{row.count.toLocaleString()}</td>
                    <td className="num">{(row.share * 100).toFixed(1)}%</td>
                    <td className="num">{row.medianDurationS.toFixed(2)} s</td>
                    <td className="num">{(row.whistleRate * 100).toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">10-Game Dataset Coverage</h2>
              <p className="panel-deck">
                Derived per-game counts only; raw optical tracking parquets remain excluded from the repo.
              </p>
            </div>
          </div>
          <div className="data-table-wrap">
            <table className="editorial-table">
              <thead>
                <tr>
                  <th>Date</th>
                  <th>Matchup</th>
                  <th className="num">Score</th>
                  <th className="num">Poss.</th>
                  <th className="num">Contacts</th>
                  <th className="num">Whistle</th>
                </tr>
              </thead>
              <tbody>
                {overview.games.map((g) => (
                  <tr key={g.gameId}>
                    <td className="mono" style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
                      {g.gameDate}
                    </td>
                    <td className="mono" style={{ fontWeight: 600 }}>
                      {g.awayAbbr} @ {g.homeAbbr}
                    </td>
                    <td className="num">
                      {g.awayScore}–{g.homeScore}
                    </td>
                    <td className="num">{g.nPossessions}</td>
                    <td className="num">{g.nContacts.toLocaleString()}</td>
                    <td className="num">{(g.whistleRate * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* 3. Interactive Tab Directory */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Analysis Directory — What Each View Covers</h2>
            <p className="panel-deck">
              Navigate directly to any analytical surface below or via the top navigation bar.
            </p>
          </div>
        </div>

        <div className="two-col" style={{ gap: 14 }}>
          {MODULES.map((m) => (
            <div
              key={m.id}
              style={{
                border: "1px solid var(--border-hairline)",
                background: "var(--bg-inset)",
                borderRadius: 2,
                padding: "16px 18px",
                display: "flex",
                flexDirection: "column",
                justifyContent: "space-between",
                gap: 12,
              }}
            >
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 8 }}>
                  <span className="mono" style={{ fontSize: 11, fontWeight: 600, color: "var(--accent-terra)" }}>
                    SECTION {m.num} · {m.subtitle.toUpperCase()}
                  </span>
                </div>
                <h3 className="serif" style={{ margin: "4px 0 8px", fontSize: 21, fontWeight: 600 }}>
                  {m.title}
                </h3>
                <p style={{ margin: "0 0 8px", fontSize: 13, color: "var(--ink-primary)", lineHeight: 1.5 }}>
                  {m.analyzes}
                </p>
                <div style={{ fontSize: 12, color: "var(--ink-secondary)", lineHeight: 1.45 }}>
                  <strong style={{ color: "var(--ink-primary)" }}>Key Outputs:</strong> {m.keyOutputs}
                </div>
              </div>

              <div>
                <button className="btn primary" onClick={() => onNavigate(m.id)}>
                  {m.cta}
                </button>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
