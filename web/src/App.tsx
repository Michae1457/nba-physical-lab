import { useEffect, useState } from "react";
import { DetectorLab } from "./components/DetectorLab";
import { FilmRoom } from "./components/FilmRoom";
import { OfficiatingValue } from "./components/OfficiatingValue";
import { OverviewGuide, type AppTabId } from "./components/OverviewGuide";
import { PlayersTeams } from "./components/PlayersTeams";
import { THEME_ORDER, THEMES, type ThemeId } from "./theme";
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
  const [themeId, setThemeId] = useState<ThemeId>(() => {
    const saved = window.localStorage.getItem("nba_phys_theme") as ThemeId | null;
    return saved && saved in THEMES ? saved : "editorial";
  });
  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [clips, setClips] = useState<FeaturedClip[] | null>(null);
  const [tlab, setTlab] = useState<ThresholdLabData | null>(null);
  const [playersTeams, setPlayersTeams] = useState<PlayersTeamsData | null>(null);
  const [apps, setApps] = useState<ApplicationsData | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.dataset.theme = themeId;
    window.localStorage.setItem("nba_phys_theme", themeId);
  }, [themeId]);

  const theme = THEMES[themeId];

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

        <div className="masthead-right">
          <div className="theme-switcher" role="group" aria-label="Visual style">
            {THEME_ORDER.map((id) => (
              <button
                key={id}
                className={`theme-pill ${themeId === id ? "active" : ""}`}
                onClick={() => setThemeId(id)}
                title={THEMES[id].shortDesc}
              >
                {THEMES[id].label}
              </button>
            ))}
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
        </div>
      </header>

      {err && (
        <div className="panel" style={{ marginTop: 20, borderColor: "var(--accent-terra)", color: "var(--accent-terra)" }}>
          <strong>Failed to load data bundle:</strong> {err}
        </div>
      )}

      {!err && (!overview || !clips || !tlab || !playersTeams || !apps) && (
        <div className="panel" style={{ marginTop: 20 }}>Loading telemetry bundle...</div>
      )}

      {overview && clips && tlab && playersTeams && apps && (
        <main style={{ marginTop: 20 }}>
          {tab === "overview" && <OverviewGuide overview={overview} onNavigate={setTab} />}
          {tab === "film" && <FilmRoom clips={clips} theme={theme} />}
          {tab === "lab" && <DetectorLab data={tlab} theme={theme} />}
          {tab === "players" && <PlayersTeams data={playersTeams} theme={theme} />}
          {tab === "officiating" && <OfficiatingValue apps={apps} overview={overview} theme={theme} />}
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
