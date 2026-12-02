import { useMemo, useState } from "react";
import type { ThemeSpec } from "../theme";
import type { PlayerRecord, PlayersTeamsData } from "../types";

interface PlayersTeamsProps {
  data: PlayersTeamsData;
  theme: ThemeSpec;
}

type SortKey =
  | "totalContacts"
  | "contactsPer100Frames"
  | "impulsePer100Frames"
  | "physicalityScore"
  | "screenContacts"
  | "driveContacts"
  | "boxoutContacts"
  | "avgSepFt"
  | "avgDefDispFt"
  | "avgRebLeverage";

function PctBar({ pct, theme }: { pct: number | null; theme: ThemeSpec }) {
  if (pct == null || !Number.isFinite(pct)) return <span className="mono" style={{ color: "var(--ink-muted)" }}>—</span>;
  const clamped = Math.max(0, Math.min(100, pct));
  const fill = clamped >= 75 ? theme.accentPrimary : clamped >= 40 ? theme.accentSecondary : theme.axisText;
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
      <span className="pct-bar-track">
        <span className="pct-bar-fill" style={{ width: `${clamped}%`, background: fill }} />
      </span>
      <span className="mono" style={{ fontSize: 11.5, minWidth: 26, textAlign: "right" }}>
        {Math.round(clamped)}
      </span>
    </span>
  );
}

export function PlayersTeams({ data, theme }: PlayersTeamsProps) {
  const POS_COLOR: Record<string, string> = {
    G: theme.posG,
    F: theme.posF,
    C: theme.posC,
  };
  const [viewMode, setViewMode] = useState<"players" | "teams">("players");
  const [search, setSearch] = useState<string>("");
  const [posFilter, setPosFilter] = useState<string>("ALL");
  const [minContacts, setMinContacts] = useState<number>(25);
  const [sortKey, setSortKey] = useState<SortKey>("contactsPer100Frames");
  const [sortDesc, setSortDesc] = useState<boolean>(true);
  const [compareIds, setCompareIds] = useState<number[]>([]);
  const [hoverPid, setHoverPid] = useState<number | null>(null);
  const [xAxis, setXAxis] = useState<"contactsPer100Frames" | "screenContacts" | "driveContacts">("contactsPer100Frames");
  const [yAxis, setYAxis] = useState<"impulsePer100Frames" | "avgSepFt" | "avgRebLeverage">("impulsePer100Frames");

  const filteredPlayers = useMemo(() => {
    const q = search.trim().toLowerCase();
    return data.players
      .filter((p) => {
        if (p.totalContacts < minContacts) return false;
        if (posFilter !== "ALL" && p.positionGroup !== posFilter) return false;
        if (q && !p.name.toLowerCase().includes(q) && !p.teamAbbr.toLowerCase().includes(q)) return false;
        return true;
      })
      .sort((a, b) => {
        const av = a[sortKey] ?? -9999;
        const bv = b[sortKey] ?? -9999;
        return sortDesc ? Number(bv) - Number(av) : Number(av) - Number(bv);
      });
  }, [data.players, search, posFilter, minContacts, sortKey, sortDesc]);

  const toggleSort = (k: SortKey) => {
    if (sortKey === k) {
      setSortDesc((d) => !d);
    } else {
      setSortKey(k);
      setSortDesc(true);
    }
  };

  const toggleCompare = (pid: number) => {
    setCompareIds((prev) => {
      if (prev.includes(pid)) return prev.filter((id) => id !== pid);
      if (prev.length >= 2) return [prev[1], pid];
      return [...prev, pid];
    });
  };

  const comparedPlayers = useMemo(
    () => compareIds.map((id) => data.players.find((p) => p.personId === id)).filter(Boolean) as PlayerRecord[],
    [compareIds, data.players]
  );

  // Scatter geometry
  const W = 720;
  const H = 310;
  const padL = 54;
  const padR = 76;
  const padT = 24;
  const padB = 38;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const scatterPts = useMemo(() => {
    return filteredPlayers.filter((p) => p[xAxis] != null && p[yAxis] != null);
  }, [filteredPlayers, xAxis, yAxis]);

  const [xMin, xMax] = useMemo(() => {
    if (scatterPts.length === 0) return [0, 1];
    const xs = scatterPts.map((p) => Number(p[xAxis]));
    return [Math.min(...xs) * 0.9, Math.max(...xs) * 1.06];
  }, [scatterPts, xAxis]);

  const [yMin, yMax] = useMemo(() => {
    if (scatterPts.length === 0) return [0, 1];
    const ys = scatterPts.map((p) => Number(p[yAxis]));
    return [Math.min(...ys) * 0.9, Math.max(...ys) * 1.06];
  }, [scatterPts, yAxis]);

  const xPx = (v: number) => padL + ((v - xMin) / Math.max(1e-6, xMax - xMin)) * pw;
  const yPx = (v: number) => padT + ph - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

  const hovered = scatterPts.find((p) => p.personId === hoverPid) ?? null;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      {/* Header Controls */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              Physicality profiles: contact rate, kinematic impulse, and positional roles
            </h2>
            <p className="panel-deck">
              Normalized per 100 tracked frames (~3.33 s of live optical tracking) so rotation minutes do not
              mask per-play physical intensity. Click up to two rows to compare side by side.
            </p>
          </div>
          <div style={{ display: "flex", gap: 6 }}>
            <button
              className={`btn ${viewMode === "players" ? "primary" : ""}`}
              onClick={() => setViewMode("players")}
            >
              Players ({data.players.length})
            </button>
            <button
              className={`btn ${viewMode === "teams" ? "primary" : ""}`}
              onClick={() => setViewMode("teams")}
            >
              Teams ({data.teams.length})
            </button>
          </div>
        </div>

        {viewMode === "players" ? (
          <>
            <div
              style={{
                display: "flex",
                flexWrap: "wrap",
                gap: 12,
                alignItems: "center",
                marginBottom: 14,
              }}
            >
              <input
                className="control-input"
                type="text"
                placeholder="Search player or team..."
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                style={{ minWidth: 220 }}
              />

              <div style={{ display: "flex", gap: 4 }}>
                {["ALL", "G", "F", "C"].map((pos) => (
                  <button
                    key={pos}
                    className={`btn ${posFilter === pos ? "active" : ""}`}
                    onClick={() => setPosFilter(pos)}
                  >
                    {pos === "ALL" ? "All Pos" : pos}
                  </button>
                ))}
              </div>

              <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12.5 }}>
                <span>Min contacts:</span>
                <input
                  type="range"
                  min={5}
                  max={150}
                  step={5}
                  value={minContacts}
                  onChange={(e) => setMinContacts(Number(e.target.value))}
                />
                <span className="mono">{minContacts}</span>
              </label>

              {compareIds.length > 0 && (
                <button className="btn" onClick={() => setCompareIds([])}>
                  Clear Comparison ({compareIds.length})
                </button>
              )}
            </div>

            {/* Side-by-side comparison drawer */}
            {comparedPlayers.length > 0 && (
              <div
                className="two-col"
                style={{
                  background: "var(--bg-inset)",
                  border: "1px solid var(--border-strong)",
                  padding: 14,
                  borderRadius: 2,
                  marginBottom: 16,
                }}
              >
                {comparedPlayers.map((p) => (
                  <div key={p.personId}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
                      <div>
                        <span className="mono" style={{ fontSize: 11.5, color: "var(--accent-terra)", fontWeight: 600 }}>
                          {p.teamAbbr} · #{p.jersey || "—"} · {p.positionGroup} · Est. {p.estHeightFt?.toFixed(2) ?? "—"} ft
                        </span>
                        <h3 className="serif" style={{ margin: "2px 0 6px", fontSize: 19 }}>
                          {p.name}
                        </h3>
                      </div>
                      <button className="btn" onClick={() => toggleCompare(p.personId)}>
                        Remove
                      </button>
                    </div>
                    <div className="mono" style={{ fontSize: 12, display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
                      <div>Total Contacts: <strong>{p.totalContacts}</strong></div>
                      <div>Rate / 100f: <strong>{p.contactsPer100Frames.toFixed(2)}</strong></div>
                      <div>Impulse / 100f: <strong>{p.impulsePer100Frames.toFixed(1)}</strong></div>
                      <div>Composite Z: <strong>{p.physicalityScore?.toFixed(2) ?? "—"}</strong></div>
                      <div>Screens / Drives: <strong>{p.screenContacts} / {p.driveContacts}</strong></div>
                      <div>Box-Outs / Hand-Chk: <strong>{p.boxoutContacts} / {p.handcheckContacts}</strong></div>
                    </div>
                  </div>
                ))}
              </div>
            )}

            {/* Interactive Scatter */}
            <div style={{ marginBottom: 18 }}>
              <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", alignItems: "center", gap: 10, marginBottom: 8 }}>
                <div style={{ display: "flex", gap: 8, alignItems: "center", fontSize: 12.5 }}>
                  <span style={{ fontWeight: 600 }}>X:</span>
                  <select className="control-select" value={xAxis} onChange={(e) => setXAxis(e.target.value as typeof xAxis)}>
                    <option value="contactsPer100Frames">Contacts / 100 Frames</option>
                    <option value="screenContacts">Screen Contacts</option>
                    <option value="driveContacts">Drive Contacts</option>
                  </select>
                  <span style={{ fontWeight: 600 }}>Y:</span>
                  <select className="control-select" value={yAxis} onChange={(e) => setYAxis(e.target.value as typeof yAxis)}>
                    <option value="impulsePer100Frames">Kinematic Impulse / 100 Frames</option>
                    <option value="avgSepFt">Avg Separation Gained (ft)</option>
                    <option value="avgRebLeverage">Rebound Leverage Score</option>
                  </select>
                </div>

                <div className="mono" style={{ fontSize: 11.5, display: "flex", gap: 12 }}>
                  {Object.entries(POS_COLOR).map(([pg, col]) => (
                    <span key={pg} style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                      <span style={{ width: 8, height: 8, borderRadius: 99, background: col, display: "inline-block" }} />
                      {pg}
                    </span>
                  ))}
                  {hovered && (
                    <span style={{ color: "var(--ink-primary)", fontWeight: 600 }}>
                      · {hovered.name} ({hovered.teamAbbr}): ({Number(hovered[xAxis]).toFixed(2)}, {Number(hovered[yAxis]).toFixed(2)})
                    </span>
                  )}
                </div>
              </div>

              <svg
                viewBox={`0 0 ${W} ${H}`}
                style={{
                  width: "100%",
                  height: "auto",
                  display: "block",
                  background: theme.chartBg,
                  border: "1px solid var(--border-hairline)",
                  borderRadius: 2,
                }}
              >
                {[0.25, 0.5, 0.75].map((f) => {
                  const yv = yMin + f * (yMax - yMin);
                  const yy = yPx(yv);
                  return (
                    <g key={f}>
                      <line x1={padL} x2={W - padR} y1={yy} y2={yy} stroke={theme.gridLine} />
                      <text x={padL - 6} y={yy + 3} fontSize={10} textAnchor="end" fontFamily="IBM Plex Mono" fill={theme.axisText}>
                        {yv.toFixed(1)}
                      </text>
                    </g>
                  );
                })}
                {[0.25, 0.5, 0.75].map((f) => {
                  const xv = xMin + f * (xMax - xMin);
                  const xx = xPx(xv);
                  return (
                    <g key={f}>
                      <line x1={xx} x2={xx} y1={padT} y2={padT + ph} stroke={theme.gridLine} />
                      <text x={xx} y={H - 12} fontSize={10} textAnchor="middle" fontFamily="IBM Plex Mono" fill={theme.axisText}>
                        {xv.toFixed(1)}
                      </text>
                    </g>
                  );
                })}

                {scatterPts.map((p) => {
                  const cx = xPx(Number(p[xAxis]));
                  const cy = yPx(Number(p[yAxis]));
                  const isSel = compareIds.includes(p.personId);
                  const col = POS_COLOR[p.positionGroup] ?? theme.axisText;
                  return (
                    <circle
                      key={p.personId}
                      cx={cx}
                      cy={cy}
                      r={isSel ? 6.5 : hoverPid === p.personId ? 6 : 4.2}
                      fill={col}
                      fillOpacity={isSel || hoverPid === p.personId ? 1 : 0.78}
                      stroke={isSel ? theme.inkPrimary : theme.chartBg}
                      strokeWidth={isSel ? 2 : 1}
                      style={{ cursor: "pointer" }}
                      onMouseEnter={() => setHoverPid(p.personId)}
                      onMouseLeave={() => setHoverPid(null)}
                      onClick={() => toggleCompare(p.personId)}
                    />
                  );
                })}

                {/* Non-overlapping greedy labels for top outliers */}
                {(() => {
                  const placed: { x: number; y: number }[] = [];
                  return [...scatterPts]
                    .sort((a, b) => Number(b[yAxis]) - Number(a[yAxis]))
                    .slice(0, 12)
                    .map((p) => {
                      const cx = xPx(Number(p[xAxis]));
                      const cy = yPx(Number(p[yAxis]));
                      const flipLeft = cx > W - padR - 65;
                      const lx = flipLeft ? cx - 7 : cx + 7;
                      const ly = cy + 3;
                      if (placed.some((q) => Math.abs(q.x - cx) < 62 && Math.abs(q.y - ly) < 14)) {
                        return null;
                      }
                      placed.push({ x: cx, y: ly });
                      return (
                        <text
                          key={`lbl-${p.personId}`}
                          x={lx}
                          y={ly}
                          textAnchor={flipLeft ? "end" : "start"}
                          fontSize={9.5}
                          fontFamily="Plus Jakarta Sans"
                          fontWeight={600}
                          fill={theme.inkPrimary}
                          pointerEvents="none"
                        >
                          {p.name.split(" ").slice(-1)[0]}
                        </text>
                      );
                    });
                })()}
              </svg>
            </div>

            {/* Leaderboard Table */}
            <div className="data-table-wrap">
              <table className="editorial-table">
                <thead>
                  <tr>
                    <th>Player</th>
                    <th>Team</th>
                    <th>Pos</th>
                    <th className="num sortable" onClick={() => toggleSort("totalContacts")}>Contacts</th>
                    <th className="num sortable" onClick={() => toggleSort("contactsPer100Frames")}>Rate / 100f</th>
                    <th className="num sortable" onClick={() => toggleSort("impulsePer100Frames")}>Impulse / 100f</th>
                    <th className="num sortable" onClick={() => toggleSort("physicalityScore")}>Composite Z</th>
                    <th>Screen Pct</th>
                    <th>Sep. Pct</th>
                    <th>Def. Hold Pct</th>
                    <th>Reb. Pct</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredPlayers.slice(0, 60).map((p) => {
                    const isSel = compareIds.includes(p.personId);
                    return (
                      <tr
                        key={p.personId}
                        className={isSel ? "selected-row" : ""}
                        style={{ cursor: "pointer" }}
                        onClick={() => toggleCompare(p.personId)}
                      >
                        <td style={{ fontWeight: 600 }}>
                          {p.name}
                          {p.jersey && (
                            <span className="mono" style={{ color: "var(--ink-muted)", fontSize: 11, marginLeft: 5 }}>
                              #{p.jersey}
                            </span>
                          )}
                        </td>
                        <td className="mono">{p.teamAbbr}</td>
                        <td className="mono">{p.positionGroup}</td>
                        <td className="num">{p.totalContacts}</td>
                        <td className="num">{p.contactsPer100Frames.toFixed(2)}</td>
                        <td className="num">{p.impulsePer100Frames.toFixed(1)}</td>
                        <td className="num" style={{ fontWeight: 600 }}>
                          {p.physicalityScore != null ? p.physicalityScore.toFixed(2) : "—"}
                        </td>
                        <td><PctBar pct={p.pctScreen} theme={theme} /></td>
                        <td><PctBar pct={p.pctSeparation} theme={theme} /></td>
                        <td><PctBar pct={p.pctDisplacement} theme={theme} /></td>
                        <td><PctBar pct={p.pctRebound} theme={theme} /></td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <div className="data-table-wrap">
            <table className="editorial-table">
              <thead>
                <tr>
                  <th>Team</th>
                  <th className="num">Games</th>
                  <th className="num">Total Contacts</th>
                  <th className="num">Contacts / Game</th>
                  <th className="num">Screens / Game</th>
                  <th className="num">Drives / Game</th>
                  <th className="num">Off. Screen / Poss</th>
                  <th className="num">Def. Whistle Rate</th>
                  <th className="num">Off. PPP</th>
                  <th className="num">Def. PPP</th>
                </tr>
              </thead>
              <tbody>
                {[...data.teams]
                  .sort((a, b) => b.contactsPerGame - a.contactsPerGame)
                  .map((t) => (
                    <tr key={t.teamId}>
                      <td style={{ fontWeight: 700 }} className="mono">{t.teamAbbr}</td>
                      <td className="num">{t.games}</td>
                      <td className="num">{t.totalContacts.toLocaleString()}</td>
                      <td className="num">{t.contactsPerGame.toFixed(1)}</td>
                      <td className="num">{t.screenPerGame.toFixed(1)}</td>
                      <td className="num">{t.drivePerGame.toFixed(1)}</td>
                      <td className="num">{(t.offScreenShare * 100).toFixed(1)}%</td>
                      <td className="num">
                        {t.defWhistleRate != null ? `${(t.defWhistleRate * 100).toFixed(2)}%` : "—"}
                      </td>
                      <td className="num">{t.offPPP?.toFixed(3) ?? "—"}</td>
                      <td className="num">{t.defPPP?.toFixed(3) ?? "—"}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
