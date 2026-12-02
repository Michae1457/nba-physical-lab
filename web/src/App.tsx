import { useEffect, useState } from "react";
import { DetectorLab } from "./components/DetectorLab";
import { FilmRoom } from "./components/FilmRoom";
import { OfficiatingValue } from "./components/OfficiatingValue";
import { OverviewGuide, type AppTabId } from "./components/OverviewGuide";
import { PlayersTeams } from "./components/PlayersTeams";
import type {
  ApplicationsData,
  FeaturedClip,
  OverviewData,
  PlayersTeamsData,
  ThresholdLabData,
} from "./types";

const TABS: { id: AppTabId; label: string }[] = [
  { id: "overview", label: "Overview" },
  { id: "film", label: "Film Room" },
  { id: "lab", label: "Detector Lab" },
  { id: "players", label: "Players & Teams" },
  { id: "officiating", label: "Officiating & Value" },
];

export function App() {
  const [tab, setTab] = useState<AppTabId>("overview");
  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [clips, setClips] = useState<FeaturedClip[] | null>(null);
  const [tlab, setTlab] = useState<ThresholdLabData | null>(null);
  const [playersTeams, setPlayersTeams] = useState<PlayersTeamsData | null>(null);
  const [apps, setApps] = useState<ApplicationsData | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    const base = import.meta.env.BASE_URL || "./";
    const loadJson = async <T,>(name: string): Promise<T> => {
      const res = await fetch(`${base}data/${name}`);
      if (!res.ok) throw new Error(`Failed to fetch data/${name} (${res.status})`);
      return (await res.json()) as T;
    };

    Promise.all([
      loadJson<OverviewData>("overview.json"),
      loadJson<FeaturedClip[]>("featured_clips.json"),
      loadJson<ThresholdLabData>("threshold_lab.json"),
      loadJson<PlayersTeamsData>("players_teams.json"),
      loadJson<ApplicationsData>("applications.json"),
    ])
      .then(([ov, cl, tl, pt, ap]) => {
        setOverview(ov);
        setClips(cl);
        setTlab(tl);
        setPlayersTeams(pt);
        setApps(ap);
      })
      .catch((e: unknown) => {
        setErr(e instanceof Error ? e.message : String(e));
      });
  }, []);

  return (
    <div className="app-shell">
      <header className="masthead">
        <div className="masthead-brand">
          <span className="masthead-kicker">NBA Optical Tracking · 2025–26 Sample</span>
          <h1 className="masthead-title">Quantifying Physical Play in 3D Skeletal Space</h1>
          <span className="masthead-sub">
            10 regular-season games · 30 Hz world-space joint geometry · Play-by-play possession alignment
          </span>
        </div>

        <nav className="nav-tabs" aria-label="Primary sections">
          {TABS.map((t) => (
            <button
              key={t.id}
              className={`nav-tab ${tab === t.id ? "active" : ""}`}
              onClick={() => setTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </nav>
      </header>

      {overview && (
        <section className="kpi-strip" aria-label="Dataset summary">
          <div className="kpi-cell">
            <div className="kpi-label">Contact Episodes</div>
            <div className="kpi-val">{overview.headline.totalContacts.toLocaleString()}</div>
            <div className="kpi-note">{overview.headline.contactsPerGame} per game across {overview.headline.gamesAnalyzed} games</div>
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
      )}

      {err && (
        <div className="panel" style={{ borderColor: "var(--accent-terra)", color: "var(--accent-terra)" }}>
          <strong>Failed to load data bundle:</strong> {err}
        </div>
      )}

      {!err && (!overview || !clips || !tlab || !playersTeams || !apps) && (
        <div className="panel">Loading telemetry bundle...</div>
      )}

      {overview && clips && tlab && playersTeams && apps && (
        <main>
          {tab === "overview" && <OverviewGuide overview={overview} onNavigate={setTab} />}
          {tab === "film" && <FilmRoom clips={clips} />}
          {tab === "lab" && <DetectorLab data={tlab} />}
          {tab === "players" && <PlayersTeams data={playersTeams} />}
          {tab === "officiating" && <OfficiatingValue apps={apps} overview={overview} />}
        </main>
      )}

      <footer className="footer-note">
        <span>
          NBA Physicality Telemetry · 3D world-space contact detection (body &lt; 3.2 ft, 3D joint &lt; 1.15 ft,
          speed &gt; 2.0 ft/s, 5+ frames at 30 Hz)
        </span>
        <span>Raw tracking &amp; PBP data excluded; static derived telemetry bundle only.</span>
      </footer>
    </div>
  );
}

export default App;
