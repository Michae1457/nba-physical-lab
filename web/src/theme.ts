export type ThemeId = "editorial" | "arena" | "broadcast" | "chalkboard";

export interface ThemeSpec {
  id: ThemeId;
  label: string;
  shortDesc: string;
  // Chart & SVG colors
  chartBg: string;
  gridLine: string;
  axisText: string;
  inkPrimary: string;
  accentPrimary: string;   // Player B / Terra / Orange / Red
  accentSecondary: string; // Player A / Navy / Cyan / Yellow
  accentTertiary: string;  // Amber / Whistle / Highlight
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

export const THEMES: Record<ThemeId, ThemeSpec> = {
  editorial: {
    id: "editorial",
    label: "Editorial",
    shortDesc: "Cleaning the Glass / Print",
    chartBg: "#FAF8F4",
    gridLine: "#E7E2D8",
    axisText: "#6E747C",
    inkPrimary: "#141618",
    accentPrimary: "#C4452B",
    accentSecondary: "#1D4E89",
    accentTertiary: "#B45309",
    barMuted: "#DCD5C7",
    barTrack: "#EBE6DC",
    courtApron: "#E6E0D3",
    courtFloor: "#F2ECE0",
    courtPlank: "rgba(180, 165, 138, 0.22)",
    courtPaint: "#E7DEC8",
    courtLine: "#3A3732",
    courtPaintLine: "#3A3732",
    courtRim: "#C4452B",
    courtBackboard: "#141618",
    teamHomeOther: "#5B7FA8",
    teamAwayOther: "#D48370",
    skelA: "#102C4E",
    skelB: "#8A2411",
    contactHaloFill: "rgba(196, 69, 43, 0.16)",
    posG: "#1D4E89",
    posF: "#C4452B",
    posC: "#B45309",
  },
  arena: {
    id: "arena",
    label: "Arena Dark",
    shortDesc: "Second Spectrum / CourtOptix",
    chartBg: "#0E131D",
    gridLine: "#1E2738",
    axisText: "#8C98AB",
    inkPrimary: "#EEF2F6",
    accentPrimary: "#FF5A36",
    accentSecondary: "#38BDF8",
    accentTertiary: "#FBBF24",
    barMuted: "#263145",
    barTrack: "#1B2333",
    courtApron: "#080B10",
    courtFloor: "#0E131D",
    courtPlank: "rgba(148, 163, 184, 0.06)",
    courtPaint: "#161F30",
    courtLine: "rgba(226, 232, 240, 0.36)",
    courtPaintLine: "rgba(226, 232, 240, 0.45)",
    courtRim: "#FF5A36",
    courtBackboard: "#E2E8F0",
    teamHomeOther: "#2563EB",
    teamAwayOther: "#B44C35",
    skelA: "#7DD3FC",
    skelB: "#FF8566",
    contactHaloFill: "rgba(255, 90, 54, 0.24)",
    posG: "#38BDF8",
    posF: "#FF5A36",
    posC: "#FBBF24",
  },
  broadcast: {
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
  },
  chalkboard: {
    id: "chalkboard",
    label: "Chalkboard",
    shortDesc: "Coach's Tactical Board",
    chartBg: "#10221E",
    gridLine: "#1E3A33",
    axisText: "#8BA69E",
    inkPrimary: "#F1F5F3",
    accentPrimary: "#FB923C",
    accentSecondary: "#FACC15",
    accentTertiary: "#2DD4BF",
    barMuted: "#24433B",
    barTrack: "#1A322C",
    courtApron: "#091512",
    courtFloor: "#0F211D",
    courtPlank: "rgba(241, 245, 243, 0.05)",
    courtPaint: "#162E28",
    courtLine: "rgba(241, 245, 243, 0.62)",
    courtPaintLine: "rgba(241, 245, 243, 0.72)",
    courtRim: "#FB923C",
    courtBackboard: "#F1F5F3",
    teamHomeOther: "#A89332",
    teamAwayOther: "#B56335",
    skelA: "#FEF08A",
    skelB: "#FDBA74",
    contactHaloFill: "rgba(250, 204, 21, 0.22)",
    posG: "#FACC15",
    posF: "#FB923C",
    posC: "#2DD4BF",
  },
};

export const THEME_ORDER: ThemeId[] = ["editorial", "arena", "broadcast", "chalkboard"];
