export type ThemeId = "broadcast";

export interface ThemeSpec {
  id: ThemeId;
  label: string;
  shortDesc: string;
  // Chart & SVG colors
  chartBg: string;
  gridLine: string;
  axisText: string;
  inkPrimary: string;
  accentPrimary: string;
  accentSecondary: string;
  accentTertiary: string;
  barMuted: string;
  barTrack: string;
  // Court Canvas palette
  courtApron: string;
  courtFloor: string;
  courtPlank: string;
  courtPaint: string;
  courtLine: string;
  courtPaintLine: string;
  courtRim: string;
  courtBackboard: string;
  teamHomeOther: string;
  teamAwayOther: string;
  skelA: string;
  skelB: string;
  contactHaloFill: string;
  // Position scatter colors
  posG: string;
  posF: string;
  posC: string;
}

export const BROADCAST_THEME: ThemeSpec = {
  id: "broadcast",
  label: "NBA Broadcast",
  shortDesc: "NBA.com / Scorebug Classic",
  chartBg: "#F7F9FC",
  gridLine: "#E1E7F0",
  axisText: "#5B687A",
  inkPrimary: "#0D1526",
  accentPrimary: "#C8102E",
  accentSecondary: "#00529B",
  accentTertiary: "#D97706",
  barMuted: "#CBD5E1",
  barTrack: "#E2E8F0",
  courtApron: "#D5B587",
  courtFloor: "#E8CB9F",
  courtPlank: "rgba(139, 98, 48, 0.16)",
  courtPaint: "#0A2240",
  courtLine: "#1E2430",
  courtPaintLine: "#FFFFFF",
  courtRim: "#C8102E",
  courtBackboard: "#0D1526",
  teamHomeOther: "#3B7BC0",
  teamAwayOther: "#DC5B6E",
  skelA: "#00356B",
  skelB: "#8B0A1F",
  contactHaloFill: "rgba(200, 16, 46, 0.20)",
  posG: "#00529B",
  posF: "#C8102E",
  posC: "#D97706",
};
