import { useEffect, useMemo, useRef } from "react";
import type { ThemeSpec } from "../theme";
import type { ClipFrame, FeaturedClip } from "../types";

interface CourtCanvasProps {
  clip: FeaturedClip;
  frameIdx: number;
  zoomMode: "full" | "zoom";
  showSkeletons: boolean;
  theme: ThemeSpec;
}

const BONES: [number, number][] = [
  [0, 1], // nose -> neck
  [1, 2], // neck -> midHip
  [3, 4], // lShoulder -> rShoulder
  [3, 5], // lShoulder -> lElbow
  [5, 7], // lElbow -> lWrist
  [4, 6], // rShoulder -> rElbow
  [6, 8], // rElbow -> rWrist
  [9, 10], // lHip -> rHip
  [9, 11], // lHip -> lKnee
  [10, 12], // rHip -> rKnee
];

export function CourtCanvas({ clip, frameIdx, zoomMode, showSkeletons, theme }: CourtCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Compute stable zoom anchor centered on the contact episode midpoint
  const zoomBox = useMemo(() => {
    const contactFrames = clip.frames.filter((f) => f.inContact);
    const refFrames = contactFrames.length > 0 ? contactFrames : clip.frames;
    let sx = 0;
    let sy = 0;
    let cnt = 0;
    for (const f of refFrames) {
      const pA = f.players.find((p) => p[0] === clip.playerA.id);
      const pB = f.players.find((p) => p[0] === clip.playerB.id);
      if (pA && pB) {
        sx += 0.5 * (pA[2] + pB[2]);
        sy += 0.5 * (pA[3] + pB[3]);
        cnt += 1;
      }
    }
    const cx = cnt > 0 ? sx / cnt : 0;
    const cy = cnt > 0 ? sy / cnt : 0;
    // Aspect ~ 98 : 54 ≈ 1.815
    const hw = 17.5;
    const hh = 9.65;
    const clampedCx = Math.max(-49 + hw, Math.min(49 - hw, cx));
    const clampedCy = Math.max(-27 + hh, Math.min(27 - hh, cy));
    return {
      xMin: clampedCx - hw,
      xMax: clampedCx + hw,
      yMin: clampedCy - hh,
      yMax: clampedCy + hh,
    };
  }, [clip]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || clip.frames.length === 0) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const cssW = canvas.clientWidth || 780;
    const cssH = Math.round(cssW * (54 / 98));
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
      canvas.style.height = `${cssH}px`;
    }

    ctx.save();
    ctx.scale(dpr, dpr);

    const view =
      zoomMode === "zoom"
        ? zoomBox
        : { xMin: -49, xMax: 49, yMin: -27, yMax: 27 };

    const toPx = (x: number, y: number): [number, number] => {
      const px = ((x - view.xMin) / (view.xMax - view.xMin)) * cssW;
      const py = ((view.yMax - y) / (view.yMax - view.yMin)) * cssH;
      return [px, py];
    };
    const scaleFt = cssW / (view.xMax - view.xMin);

    // Outer apron
    ctx.fillStyle = theme.courtApron;
    ctx.fillRect(0, 0, cssW, cssH);

    // Hardwood floor
    const [flX0, flY0] = toPx(-47, 25);
    const [flX1, flY1] = toPx(47, -25);
    ctx.fillStyle = theme.courtFloor;
    ctx.fillRect(flX0, flY0, flX1 - flX0, flY1 - flY0);

    // Subtle hardwood plank lines
    ctx.strokeStyle = theme.courtPlank;
    ctx.lineWidth = 1;
    for (let y = -23; y <= 23; y += 2) {
      const [, py] = toPx(0, y);
      ctx.beginPath();
      ctx.moveTo(flX0, py);
      ctx.lineTo(flX1, py);
      ctx.stroke();
    }

    // Paint rectangles
    ctx.fillStyle = theme.courtPaint;
    const [lpX0, lpY0] = toPx(-47, 8);
    const [lpX1, lpY1] = toPx(-28, -8);
    ctx.fillRect(lpX0, lpY0, lpX1 - lpX0, lpY1 - lpY0);

    const [rpX0, rpY0] = toPx(28, 8);
    const [rpX1, rpY1] = toPx(47, -8);
    ctx.fillRect(rpX0, rpY0, rpX1 - rpX0, rpY1 - rpY0);

    // Court markings
    ctx.strokeStyle = theme.courtLine;
    ctx.lineWidth = 1.4;
    ctx.strokeRect(flX0, flY0, flX1 - flX0, flY1 - flY0);

    // Half-court line & center circle
    const [hx, hy0] = toPx(0, 25);
    const [, hy1] = toPx(0, -25);
    ctx.beginPath();
    ctx.moveTo(hx, hy0);
    ctx.lineTo(hx, hy1);
    ctx.stroke();

    const [cx0, cy0] = toPx(0, 0);
    ctx.beginPath();
    ctx.arc(cx0, cy0, 6 * scaleFt, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx0, cy0, 2 * scaleFt, 0, Math.PI * 2);
    ctx.stroke();

    // Paint outlines & FT circles
    ctx.strokeStyle = theme.courtPaintLine;
    ctx.strokeRect(lpX0, lpY0, lpX1 - lpX0, lpY1 - lpY0);
    ctx.strokeRect(rpX0, rpY0, rpX1 - rpX0, rpY1 - rpY0);

    // Left FT circle (solid right half, dashed left half)
    const [lfx, lfy] = toPx(-28, 0);
    ctx.strokeStyle = theme.courtLine;
    ctx.beginPath();
    ctx.arc(lfx, lfy, 6 * scaleFt, -Math.PI / 2, Math.PI / 2);
    ctx.stroke();
    ctx.save();
    ctx.strokeStyle = theme.courtPaintLine;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.arc(lfx, lfy, 6 * scaleFt, Math.PI / 2, (3 * Math.PI) / 2);
    ctx.stroke();
    ctx.restore();

    // Right FT circle
    const [rfx, rfy] = toPx(28, 0);
    ctx.strokeStyle = theme.courtLine;
    ctx.beginPath();
    ctx.arc(rfx, rfy, 6 * scaleFt, Math.PI / 2, (3 * Math.PI) / 2);
    ctx.stroke();
    ctx.save();
    ctx.strokeStyle = theme.courtPaintLine;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.arc(rfx, rfy, 6 * scaleFt, -Math.PI / 2, Math.PI / 2);
    ctx.stroke();
    ctx.restore();

    // Three-point lines (straight corner lines + 23.75 ft arc around hoops at +-41.75)
    ctx.strokeStyle = theme.courtLine;
    const cornerDx = Math.sqrt(23.75 ** 2 - 22 ** 2); // ~8.94 ft from hoop -> +-32.81
    const arcTheta = Math.asin(22 / 23.75);

    // Left 3pt
    const [lhx, lhy] = toPx(-41.75, 0);
    const [l3tX, l3tY] = toPx(-47, 22);
    const [l3tEndX, l3tEndY] = toPx(-41.75 + cornerDx, 22);
    const [l3bX, l3bY] = toPx(-47, -22);
    ctx.beginPath();
    ctx.moveTo(l3tX, l3tY);
    ctx.lineTo(l3tEndX, l3tEndY);
    ctx.arc(lhx, lhy, 23.75 * scaleFt, -arcTheta, arcTheta);
    ctx.lineTo(l3bX, l3bY);
    ctx.stroke();

    // Right 3pt
    const [rhx, rhy] = toPx(41.75, 0);
    const [r3tX, r3tY] = toPx(47, 22);
    const [r3tEndX, r3tEndY] = toPx(41.75 - cornerDx, 22);
    const [r3bX, r3bY] = toPx(47, -22);
    ctx.beginPath();
    ctx.moveTo(r3tX, r3tY);
    ctx.lineTo(r3tEndX, r3tEndY);
    ctx.arc(rhx, rhy, 23.75 * scaleFt, Math.PI + arcTheta, Math.PI - arcTheta, true);
    ctx.lineTo(r3bX, r3bY);
    ctx.stroke();

    // Restricted areas + hoops + backboards
    ctx.strokeStyle = theme.courtPaintLine;
    ctx.beginPath();
    ctx.arc(lhx, lhy, 4 * scaleFt, -Math.PI / 2, Math.PI / 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(rhx, rhy, 4 * scaleFt, Math.PI / 2, (3 * Math.PI) / 2);
    ctx.stroke();

    // Backboards & rims
    ctx.lineWidth = 2.2;
    ctx.strokeStyle = theme.courtBackboard;
    const [lbx, lby0] = toPx(-43, 3);
    const [, lby1] = toPx(-43, -3);
    ctx.beginPath();
    ctx.moveTo(lbx, lby0);
    ctx.lineTo(lbx, lby1);
    ctx.stroke();

    const [rbx, rby0] = toPx(43, 3);
    const [, rby1] = toPx(43, -3);
    ctx.beginPath();
    ctx.moveTo(rbx, rby0);
    ctx.lineTo(rbx, rby1);
    ctx.stroke();

    ctx.strokeStyle = theme.courtRim;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(lhx, lhy, Math.max(3, 0.75 * scaleFt), 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(rhx, rhy, Math.max(3, 0.75 * scaleFt), 0, Math.PI * 2);
    ctx.stroke();

    // Active frame data
    const cur: ClipFrame = clip.frames[Math.min(frameIdx, clip.frames.length - 1)];

    // Motion trails for Player A and Player B (last 10 frames)
    const trailStart = Math.max(0, frameIdx - 10);
    const drawTrail = (pid: number, color: string) => {
      const pts: [number, number][] = [];
      for (let i = trailStart; i <= frameIdx; i++) {
        const p = clip.frames[i]?.players.find((row) => row[0] === pid);
        if (p) pts.push(toPx(p[2], p[3]));
      }
      if (pts.length < 2) return;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = zoomMode === "zoom" ? 2.5 : 1.8;
      ctx.globalAlpha = 0.55;
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.stroke();
      ctx.restore();
    };
    drawTrail(clip.playerA.id, theme.accentSecondary);
    drawTrail(clip.playerB.id, theme.accentPrimary);

    // Highlight contact ring if inContact
    const pA = cur.players.find((p) => p[0] === clip.playerA.id);
    const pB = cur.players.find((p) => p[0] === clip.playerB.id);
    if (pA && pB && cur.inContact) {
      const [mx, my] = toPx(0.5 * (pA[2] + pB[2]), 0.5 * (pA[3] + pB[3]));
      ctx.save();
      ctx.fillStyle = theme.contactHaloFill;
      ctx.strokeStyle = theme.accentPrimary;
      ctx.lineWidth = 1.8;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.arc(mx, my, Math.max(14, 2.3 * scaleFt), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // Draw all 10 players
    const discR = zoomMode === "zoom" ? Math.max(10, 0.72 * scaleFt) : Math.max(7.5, 0.92 * scaleFt);
    for (const [pid, teamSide, x, y] of cur.players) {
      const [px, py] = toPx(x, y);
      const isActor = pid === clip.playerA.id || pid === clip.playerB.id;
      const isA = pid === clip.playerA.id;
      const fill = isA
        ? theme.accentSecondary
        : pid === clip.playerB.id
          ? theme.accentPrimary
          : teamSide === 0
            ? theme.teamHomeOther
            : theme.teamAwayOther;

      const darkLabel =
        (theme.id === "chalkboard" && isActor) || (theme.id === "arena" && isA);

      ctx.save();
      ctx.globalAlpha = isActor ? 1.0 : 0.78;
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.arc(px, py, isActor ? discR * 1.15 : discR, 0, Math.PI * 2);
      ctx.fill();

      ctx.lineWidth = isActor ? 2 : 1;
      ctx.strokeStyle = theme.id === "arena" || theme.id === "chalkboard" ? theme.courtFloor : "#FFFFFF";
      ctx.stroke();

      const jersey = clip.roster[String(pid)]?.jersey || "";
      if (jersey) {
        ctx.fillStyle = darkLabel ? "#0B0F17" : "#FFFFFF";
        ctx.font = `600 ${Math.max(8.5, Math.round(discR * 0.95))}px "IBM Plex Mono", monospace`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(jersey, px, py + 0.5);
      }
      ctx.restore();
    }

    // Draw 11-bone skeletons for Player A & Player B
    const drawSkel = (
      joints: ([number | null, number | null, number | null])[] | null,
      strokeColor: string
    ) => {
      if (!joints || !showSkeletons) return;
      ctx.save();
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = zoomMode === "zoom" ? 2.6 : 1.7;
      ctx.lineCap = "round";
      for (const [u, v] of BONES) {
        const ju = joints[u];
        const jv = joints[v];
        if (!ju || !jv || ju[0] == null || ju[1] == null || jv[0] == null || jv[1] == null) continue;
        const [x0, y0] = toPx(ju[0], ju[1]);
        const [x1, y1] = toPx(jv[0], jv[1]);
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
      }
      // Draw wrists and head dots
      ctx.fillStyle = theme.inkPrimary;
      for (const jIdx of [0, 7, 8]) {
        const pt = joints[jIdx];
        if (!pt || pt[0] == null || pt[1] == null) continue;
        const [jx, jy] = toPx(pt[0], pt[1]);
        ctx.beginPath();
        ctx.arc(jx, jy, zoomMode === "zoom" ? 3 : 2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    };

    drawSkel(cur.skelA, theme.skelA);
    drawSkel(cur.skelB, theme.skelB);

    // Draw basketball
    if (cur.ball) {
      const [bx, by] = toPx(cur.ball[0], cur.ball[1]);
      const bz = cur.ball[2] ?? 4;
      const br = Math.max(4.5, (0.42 + Math.min(bz, 12) * 0.02) * scaleFt);
      ctx.save();
      ctx.fillStyle = "#E06D22";
      ctx.strokeStyle = theme.inkPrimary;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(bx, by, br, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore();
  }, [clip, frameIdx, zoomMode, showSkeletons, zoomBox, theme]);

  return (
    <canvas
      ref={canvasRef}
      style={{
        width: "100%",
        display: "block",
        borderRadius: "2px",
        border: "1px solid var(--border-hairline)",
      }}
    />
  );
}
