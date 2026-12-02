import { useEffect, useMemo, useState } from "react";
import type { ThemeSpec } from "../theme";
import type { FeaturedClip } from "../types";
import { CourtCanvas } from "./CourtCanvas";
import { TelemetryStrip } from "./TelemetryStrip";

const TYPE_LABELS: Record<string, string> = {
  on_ball_screen: "On-Ball Screen",
  off_ball_screen: "Off-Ball Screen",
  drive: "Drive Contact",
  post_boxout: "Post / Box-Out",
  handcheck_bump: "Hand-Check",
  body_bump: "Body Bump",
  general: "General",
};

const ZONE_LABELS: Record<string, string> = {
  arm_torso: "Arm → Torso",
  torso_torso: "Torso → Torso",
  lower_body: "Lower Body",
};

interface FilmRoomProps {
  clips: FeaturedClip[];
  theme: ThemeSpec;
}

export function FilmRoom({ clips, theme }: FilmRoomProps) {
  const [typeFilter, setTypeFilter] = useState<string>("ALL");
  const [whistleFilter, setWhistleFilter] = useState<string>("ALL");
  const [selectedId, setSelectedId] = useState<string>(clips[0]?.id ?? "");
  const [frameIdx, setFrameIdx] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(true);
  const [speedMult, setSpeedMult] = useState<number>(0.5);
  const [zoomMode, setZoomMode] = useState<"full" | "zoom">("zoom");
  const [showSkeletons, setShowSkeletons] = useState<boolean>(true);

  const filtered = useMemo(() => {
    return clips.filter((c) => {
      if (typeFilter !== "ALL" && c.contactType !== typeFilter) return false;
      if (whistleFilter === "WHISTLED" && c.whistle !== 1) return false;
      if (whistleFilter === "PLAYON" && c.whistle !== 0) return false;
      return true;
    });
  }, [clips, typeFilter, whistleFilter]);

  const activeClip = useMemo(() => {
    return filtered.find((c) => c.id === selectedId) ?? filtered[0] ?? clips[0];
  }, [filtered, selectedId, clips]);

  // Reset frame index to a couple frames before contact when clip changes
  useEffect(() => {
    if (!activeClip) return;
    const firstContact = activeClip.frames.findIndex((f) => f.inContact);
    setFrameIdx(firstContact > 8 ? firstContact - 8 : 0);
  }, [activeClip?.id]);

  // 30 Hz playback loop scaled by speedMult
  useEffect(() => {
    if (!playing || !activeClip || activeClip.frames.length === 0) return;
    const intervalMs = Math.max(16, Math.round(33.33 / speedMult));
    const timer = window.setInterval(() => {
      setFrameIdx((prev) => (prev + 1 >= activeClip.frames.length ? 0 : prev + 1));
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [playing, speedMult, activeClip]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (!activeClip) return;
      if (e.code === "Space") {
        e.preventDefault();
        setPlaying((p) => !p);
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        setPlaying(false);
        setFrameIdx((p) => Math.min(activeClip.frames.length - 1, p + 1));
      } else if (e.code === "ArrowLeft") {
        e.preventDefault();
        setPlaying(false);
        setFrameIdx((p) => Math.max(0, p - 1));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [activeClip]);

  if (!activeClip) {
    return <div className="panel">No featured clips available.</div>;
  }

  const nFrames = activeClip.frames.length;
  const isInitiatorA = activeClip.initiatorId === activeClip.playerA.id;
  const isInitiatorB = activeClip.initiatorId === activeClip.playerB.id;

  return (
    <div className="film-grid">
      {/* Left: Court Stage + Playback + Synchronized Telemetry */}
      <div className="court-stage">
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            justifyContent: "space-between",
            alignItems: "baseline",
            gap: 10,
            marginBottom: 12,
          }}
        >
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <span className="mono" style={{ fontSize: 12, color: "var(--ink-secondary)" }}>
                {activeClip.matchup} · {activeClip.gameDate} · {activeClip.clockLabel}
              </span>
              <span className="tag terra">
                {TYPE_LABELS[activeClip.contactType] ?? activeClip.contactType}
              </span>
              <span className="tag">
                {ZONE_LABELS[activeClip.dominantZone] ?? activeClip.dominantZone}
              </span>
              <span className={`tag ${activeClip.whistle ? "amber" : ""}`}>
                {activeClip.whistle
                  ? `Foul Called${activeClip.foulType ? ` (${activeClip.foulType})` : ""}`
                  : "Play-On (No Whistle)"}
              </span>
            </div>
            <h2 className="serif" style={{ margin: "6px 0 2px", fontSize: 22, fontWeight: 600 }}>
              <span style={{ color: "var(--accent-navy)" }}>
                #{activeClip.playerA.jersey !== "" ? activeClip.playerA.jersey : "—"} {activeClip.playerA.name}
              </span>{" "}
              <span style={{ color: "var(--ink-muted)", fontWeight: 400, fontSize: 16 }}>vs.</span>{" "}
              <span style={{ color: "var(--accent-terra)" }}>
                #{activeClip.playerB.jersey !== "" ? activeClip.playerB.jersey : "—"} {activeClip.playerB.name}
              </span>
            </h2>
          </div>

          <div style={{ display: "flex", gap: 6 }}>
            <button
              className={`btn ${zoomMode === "zoom" ? "active" : ""}`}
              onClick={() => setZoomMode((m) => (m === "zoom" ? "full" : "zoom"))}
            >
              {zoomMode === "zoom" ? "Action Zoom 2.4×" : "Full Court"}
            </button>
            <button
              className={`btn ${showSkeletons ? "active" : ""}`}
              onClick={() => setShowSkeletons((s) => !s)}
            >
              {showSkeletons ? "3D Skeletons: ON" : "3D Skeletons: OFF"}
            </button>
          </div>
        </div>

        <CourtCanvas
          clip={activeClip}
          frameIdx={frameIdx}
          zoomMode={zoomMode}
          showSkeletons={showSkeletons}
          theme={theme}
        />

        {/* Playback Controls */}
        <div className="playback-bar">
          <button className="btn primary" onClick={() => setPlaying((p) => !p)}>
            {playing ? "Pause" : "Play"}
          </button>
          <button
            className="btn"
            onClick={() => {
              setPlaying(false);
              setFrameIdx((p) => Math.max(0, p - 1));
            }}
          >
            ← Step
          </button>
          <button
            className="btn"
            onClick={() => {
              setPlaying(false);
              setFrameIdx((p) => Math.min(nFrames - 1, p + 1));
            }}
          >
            Step →
          </button>

          <input
            type="range"
            min={0}
            max={Math.max(0, nFrames - 1)}
            value={frameIdx}
            onChange={(e) => {
              setPlaying(false);
              setFrameIdx(Number(e.target.value));
            }}
            style={{ flex: 1, minWidth: 140 }}
          />

          <div style={{ display: "flex", gap: 4 }}>
            {[0.25, 0.5, 1].map((sp) => (
              <button
                key={sp}
                className={`btn ${speedMult === sp ? "active" : ""}`}
                onClick={() => setSpeedMult(sp)}
              >
                {sp}×
              </button>
            ))}
          </div>

          <span className="mono" style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
            F:{activeClip.frames[frameIdx]?.fid} ·{" "}
            <strong style={{ color: activeClip.frames[frameIdx]?.inContact ? "var(--accent-terra)" : "var(--ink-secondary)" }}>
              {activeClip.frames[frameIdx]?.inContact ? "CONTACT" : "TRACK"}
            </strong>{" "}
            · {frameIdx + 1}/{nFrames}
          </span>
        </div>

        {/* Synchronized Telemetry */}
        <TelemetryStrip
          clip={activeClip}
          frameIdx={frameIdx}
          theme={theme}
          onSelectFrame={(idx) => {
            setPlaying(false);
            setFrameIdx(idx);
          }}
        />

        {/* Matchup Biomechanical Summary Strip */}
        <div
          className="three-col"
          style={{
            marginTop: 14,
            paddingTop: 12,
            borderTop: "1px solid var(--border-hairline)",
          }}
        >
          <div style={{ background: "var(--accent-navy-soft)", padding: "10px 12px", borderRadius: 2 }}>
            <div className="mono" style={{ fontSize: 10.5, color: "var(--accent-navy)", fontWeight: 600 }}>
              {activeClip.playerA.team} · {activeClip.playerA.pos}{" "}
              {isInitiatorA ? "· INITIATOR" : activeClip.absorberId === activeClip.playerA.id ? "· ABSORBER" : ""}
            </div>
            <div style={{ fontWeight: 600, fontSize: 14, marginTop: 2 }}>{activeClip.playerA.name}</div>
            <div className="mono" style={{ fontSize: 12, color: "var(--ink-secondary)", marginTop: 4 }}>
              Entry {activeClip.playerA.speedStart?.toFixed(1) ?? "—"} ft/s · Δv{" "}
              {activeClip.playerA.deltaV?.toFixed(1) ?? "—"} · Peak |a|{" "}
              {activeClip.playerA.peakAccel?.toFixed(1) ?? "—"} ft/s²
            </div>
          </div>

          <div style={{ background: "var(--accent-terra-soft)", padding: "10px 12px", borderRadius: 2 }}>
            <div className="mono" style={{ fontSize: 10.5, color: "var(--accent-terra)", fontWeight: 600 }}>
              {activeClip.playerB.team} · {activeClip.playerB.pos}{" "}
              {isInitiatorB ? "· INITIATOR" : activeClip.absorberId === activeClip.playerB.id ? "· ABSORBER" : ""}
            </div>
            <div style={{ fontWeight: 600, fontSize: 14, marginTop: 2 }}>{activeClip.playerB.name}</div>
            <div className="mono" style={{ fontSize: 12, color: "var(--ink-secondary)", marginTop: 4 }}>
              Entry {activeClip.playerB.speedStart?.toFixed(1) ?? "—"} ft/s · Δv{" "}
              {activeClip.playerB.deltaV?.toFixed(1) ?? "—"} · Peak |a|{" "}
              {activeClip.playerB.peakAccel?.toFixed(1) ?? "—"} ft/s²
            </div>
          </div>

          <div style={{ background: "var(--bg-subtle)", padding: "10px 12px", borderRadius: 2 }}>
            <div className="mono" style={{ fontSize: 10.5, color: "var(--ink-secondary)", fontWeight: 600 }}>
              3D CONTACT GEOMETRY
            </div>
            <div className="mono" style={{ fontSize: 13.5, fontWeight: 600, marginTop: 3 }}>
              {activeClip.durationS.toFixed(2)}s · Peak Close{" "}
              {activeClip.prePeakClosingSpeed?.toFixed(1) ?? "—"} ft/s
            </div>
            <div className="mono" style={{ fontSize: 11.5, color: "var(--ink-secondary)", marginTop: 4 }}>
              Arm {activeClip.minArmTorsoDist?.toFixed(2) ?? "—"}ft · Torso{" "}
              {activeClip.minTorsoTorsoDist?.toFixed(2) ?? "—"}ft · Low{" "}
              {activeClip.minLowerDist?.toFixed(2) ?? "—"}ft
            </div>
          </div>
        </div>
      </div>

      {/* Right: Curated Event Tape */}
      <aside className="event-tape">
        <div style={{ padding: "14px 14px 10px", borderBottom: "1px solid var(--border-hairline)" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
            <h3 className="serif" style={{ margin: 0, fontSize: 17, fontWeight: 600 }}>
              Curated Clip Tape
            </h3>
            <span className="mono" style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
              {filtered.length} clips
            </span>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6, marginTop: 10 }}>
            <select
              className="control-select"
              value={typeFilter}
              onChange={(e) => setTypeFilter(e.target.value)}
            >
              <option value="ALL">All Types</option>
              {Object.entries(TYPE_LABELS).map(([k, lbl]) => (
                <option key={k} value={k}>
                  {lbl}
                </option>
              ))}
            </select>
            <select
              className="control-select"
              value={whistleFilter}
              onChange={(e) => setWhistleFilter(e.target.value)}
            >
              <option value="ALL">All Calls</option>
              <option value="WHISTLED">Whistled Foul</option>
              <option value="PLAYON">Play-On Only</option>
            </select>
          </div>
        </div>

        <div className="event-tape-list">
          {filtered.map((c) => {
            const isSel = c.id === activeClip.id;
            return (
              <button
                key={c.id}
                className={`event-item ${isSel ? "selected" : ""}`}
                onClick={() => setSelectedId(c.id)}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                  <span className="mono" style={{ fontSize: 11, color: "var(--ink-secondary)" }}>
                    {c.matchup} · {c.clockLabel}
                  </span>
                  {c.whistle === 1 && <span className="tag amber">Foul</span>}
                </div>
                <div style={{ fontWeight: 600, fontSize: 13.5, marginTop: 3 }}>
                  {c.playerA.name} <span style={{ color: "var(--ink-muted)", fontWeight: 400 }}>vs.</span>{" "}
                  {c.playerB.name}
                </div>
                <div
                  className="mono"
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    fontSize: 11,
                    color: "var(--ink-secondary)",
                    marginTop: 4,
                  }}
                >
                  <span>{TYPE_LABELS[c.contactType] ?? c.contactType}</span>
                  <span>
                    {c.minJointDist.toFixed(2)}ft · {c.prePeakClosingSpeed?.toFixed(1) ?? "—"} ft/s
                  </span>
                </div>
              </button>
            );
          })}
        </div>
      </aside>
    </div>
  );
}
