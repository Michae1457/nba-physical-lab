export interface GameSummary {
  gameId: string;
  gameDate: string;
  homeAbbr: string;
  awayAbbr: string;
  homeScore: number;
  awayScore: number;
  nPossessions: number;
  nContacts: number;
  whistleRate: number;
  meanClosingSpeed: number;
}

export interface ContactTypeRow {
  type: string;
  coarseType: string;
  count: number;
  share: number;
  whistleRate: number;
  medianDurationS: number;
  medianClosingSpeed: number;
}

export interface ZoneRow {
  zone: string;
  count: number;
  share: number;
  whistleRate: number;
}

export interface HistogramData {
  edges: number[];
  counts: number[];
}

export interface OverviewData {
  anonymized: boolean;
  games: GameSummary[];
  headline: {
    gamesAnalyzed: number;
    totalContacts: number;
    contactsPerGame: number;
    medianDurationS: number;
    p95DurationS: number;
    foulRecall: number;
    whistleRate: number;
    distinctPlayers: number;
    totalPossessions: number;
    meanPPP: number;
  };
  contactTypeMix: ContactTypeRow[];
  zoneMix: ZoneRow[];
  durationHist: HistogramData;
  closingHist: HistogramData;
}

export interface ClipPlayerCard {
  id: number;
  name: string;
  team: string;
  pos: string;
  jersey: string;
  deltaV: number | null;
  peakAccel: number | null;
  speedStart: number | null;
}

export interface ClipFrame {
  fid: number;
  gc: number | null;
  ball: [number, number, number] | null;
  // [personId, teamSide(0=home,1=away), x, y, speed]
  players: [number, number, number, number, number][];
  // 13 joints in [x, y, z] feet order:
  // 0:nose,1:neck,2:midHip,3:lShoulder,4:rShoulder,5:lElbow,6:rElbow,7:lWrist,8:rWrist,9:lHip,10:rHip,11:lKnee,12:rKnee
  skelA: ([number | null, number | null, number | null])[] | null;
  skelB: ([number | null, number | null, number | null])[] | null;
  speedA: number | null;
  speedB: number | null;
  bodyDist: number | null;
  jointDist: number | null;
  armDist: number | null;
  torsoDist: number | null;
  lowerDist: number | null;
  approach: number | null;
  inContact: boolean;
}

export interface FeaturedClip {
  id: string;
  gameId: string;
  gameDate: string;
  matchup: string;
  homeAbbr: string;
  awayAbbr: string;
  period: number;
  clockLabel: string;
  frameStart: number;
  frameEnd: number;
  contactType: string;
  coarseType: string;
  dominantZone: string;
  isOnBall: boolean;
  whistle: number;
  foulType: string | null;
  durationS: number;
  prePeakClosingSpeed: number | null;
  minBodyDist: number;
  minJointDist: number;
  minArmTorsoDist: number | null;
  minTorsoTorsoDist: number | null;
  minLowerDist: number | null;
  playerA: ClipPlayerCard;
  playerB: ClipPlayerCard;
  initiatorId: number | null;
  absorberId: number | null;
  roster: Record<string, { name: string; jersey: string; teamSide: number }>;
  frames: ClipFrame[];
}

export interface AblationRow {
  variant: string;
  n_contacts: number;
  total_contact_frames: number;
  median_duration_s: number | null;
  foul_recall: number;
  whistle_rate: number;
  manual_precision: number;
  manual_recall: number;
  manual_f1: number;
}

export interface SweepCell {
  body: number;
  joint: number;
  speed: number;
  pace: boolean;
  nContacts: number;
  medianDurationS: number | null;
  foulRecall: number;
  manualF1: number;
}

export interface ThresholdLabData {
  sampleGameId: string;
  ablation: AblationRow[];
  distributions: {
    bodyDist: HistogramData;
    jointDist: HistogramData;
    speed: HistogramData;
  };
  sweepGrid: SweepCell[];
}

export interface PlayerRecord {
  personId: number;
  name: string;
  teamAbbr: string;
  positionGroup: string;
  jersey: string;
  estHeightFt: number | null;
  games: number;
  trackedFrames: number;
  totalContacts: number;
  contactsPer100Frames: number;
  screenContacts: number;
  driveContacts: number;
  boxoutContacts: number;
  handcheckContacts: number;
  sumImpulse: number;
  impulsePer100Frames: number;
  meanPeakAccel: number | null;
  screensSet: number;
  screenDispFt: number | null;
  screenSlowdownPct: number | null;
  sepEvents: number;
  avgSepFt: number | null;
  defContacts: number;
  avgDefDispFt: number | null;
  rebEvents: number;
  avgRebLeverage: number | null;
  reboundRate: number | null;
  physicalityScore: number | null;
  pctScreen: number | null;
  pctRebound: number | null;
  pctSeparation: number | null;
  pctDisplacement: number | null;
  pctLoad: number;
}

export interface TeamRecord {
  teamId: number;
  teamAbbr: string;
  games: number;
  totalContacts: number;
  contactsPerGame: number;
  screenPerGame: number;
  drivePerGame: number;
  offPPP: number | null;
  defPPP: number | null;
  defWhistleRate: number | null;
  offScreenShare: number;
}

export interface PlayersTeamsData {
  players: PlayerRecord[];
  teams: TeamRecord[];
}

export interface WhistleGroupRow {
  whistle_rate: number;
  whistles: number;
  n: number;
  contact_type?: string;
  dominant_zone?: string;
  is_on_ball?: boolean;
  closing_quartile?: string;
}

export interface TreatmentEffectBlock {
  share: number;
  nTreated: number;
  nControl: number;
  pppTreated: number | null;
  pppControl: number | null;
  matched: {
    ate: number | null;
    ci_low: number | null;
    ci_high: number | null;
    n_matched_pairs: number;
  };
  fe: {
    coef_treatment: number | null;
    se_hc1: number | null;
    ci_low: number | null;
    ci_high: number | null;
    n: number;
  };
  placebo: {
    ate: number | null;
    ci_low: number | null;
    ci_high: number | null;
    n_matched_pairs: number;
  };
}

export interface ApplicationsData {
  referee: {
    overall: { whistle_rate: number; whistles: number; n: number };
    byType: WhistleGroupRow[];
    byZone: WhistleGroupRow[];
    byOnBall: WhistleGroupRow[];
    byClosingQuartile: WhistleGroupRow[];
  };
  load: {
    peakAccelQuantiles: Record<string, number>;
    impulseQuantiles: Record<string, number>;
    highImpactThreshold: number;
    highImpactShare: number;
    byPositionGroup: {
      positionGroup: string;
      nPlayers: number;
      medianImpulsePer100: number;
      medianContactsPer100: number;
      medianPeakAccel: number | null;
    }[];
  };
  possessionValue: {
    totalPossessions: number;
    meanPPP: number;
    endTypeCounts: Record<string, number>;
    treatments: Record<string, TreatmentEffectBlock>;
  };
}
