import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { CurvePoint, ReplayEvent, ReplayPlayer } from "../api";
import { eventTypeLabel, formatClock } from "../lib/display";
import { findTurningPoints, MAX_CURVE_GAP_MS } from "../lib/replayFrame";
import type { FilmClipRef } from "../lib/studioStore";

export type AliveSnapshot = {
  tMs: number;
  atk: number;
  def: number;
};

type FilmProbabilityBandProps = {
  attackerTag: string;
  defenderTag: string;
  perspective: "atk" | "def";
  modelName: string;
  points: CurvePoint[];
  durationMs: number;
  currentMs: number;
  clip: FilmClipRef | null;
  events: ReplayEvent[];
  players?: Record<string, ReplayPlayer>;
  showCasts: boolean;
  aliveSeries: AliveSnapshot[];
  loading?: boolean;
  emptyMessage?: string;
  onSeek: (ms: number) => void;
  onSeekCommit?: () => void;
  onPauseForScrub?: () => void;
};

type SampleTuple = [number, number, boolean]; // [action_ms, prob, is_terminal]

function atIndex(rows: SampleTuple[], ms: number): number {
  let lo = 0;
  let hi = rows.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (rows[mid][0] <= ms) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1;
}

function aliveAtMs(series: AliveSnapshot[], ms: number): { atk: number; def: number } | null {
  if (!series.length) return null;
  let best = series[0];
  for (let i = 0; i < series.length; i++) {
    if (series[i].tMs <= ms) best = series[i];
    else break;
  }
  return { atk: best.atk, def: best.def };
}

export function FilmProbabilityBand({
  attackerTag,
  defenderTag,
  perspective,
  modelName,
  points,
  durationMs,
  currentMs,
  clip,
  events,
  players,
  showCasts,
  aliveSeries,
  loading = false,
  emptyMessage,
  onSeek,
  onSeekCommit,
  onPauseForScrub,
}: FilmProbabilityBandProps) {
  const plotCanvasRef = useRef<HTMLCanvasElement>(null);
  const lifeCanvasRef = useRef<HTMLCanvasElement>(null);
  const draggingRef = useRef(false);
  const [hoverMs, setHoverMs] = useState<number | null>(null);
  const [flashKey, setFlashKey] = useState(0);
  const prevProbRef = useRef<number | null>(null);
  const prevMsRef = useRef<number>(currentMs);

  const safeDuration = Math.max(1000, durationMs);
  const samples = useMemo<SampleTuple[]>(() => {
    return points
      .map(pt => {
        const ms = Math.max(0, Math.round(pt.action_s * 1000));
        const p = perspective === "atk" ? pt.p_atk : 1 - pt.p_atk;
        return [ms, p, Boolean(pt.is_terminal)] as SampleTuple;
      })
      .sort((a, b) => a[0] - b[0]);
  }, [points, perspective]);

  const keyEvents = useMemo(
    () => events.filter(e => ["kill", "plant", "defuse", "explode"].includes(e.type)),
    [events],
  );
  const trackEvents = useMemo(
    () =>
      events.filter(
        e => ["kill", "plant", "defuse", "explode"].includes(e.type) || (showCasts && e.type === "ability"),
      ),
    [events, showCasts],
  );

  const turningPoints = useMemo(
    () => findTurningPoints(points, events, perspective, 2),
    [points, events, perspective],
  );

  // Current readout
  const activeIdx = atIndex(samples, currentMs);
  const activeSample = activeIdx >= 0 ? samples[activeIdx] : undefined;
  const stale = Boolean(activeSample && !activeSample[2] && currentMs - activeSample[0] > 1500);
  const valid = Boolean(activeSample && !stale);
  const probText = valid && activeSample ? `${(activeSample[1] * 100).toFixed(1)}%` : "—";

  // Trigger a brief crisp telemetry highlight when crossing a >= 15pp swing during forward playback.
  useEffect(() => {
    const curP = valid && activeSample ? activeSample[1] : null;
    const prevP = prevProbRef.current;
    const dt = currentMs - prevMsRef.current;
    prevProbRef.current = curP;
    prevMsRef.current = currentMs;
    if (curP != null && prevP != null && dt > 0 && dt < 2500 && Math.abs(curP - prevP) >= 0.15) {
      setFlashKey(k => k + 1);
    }
  }, [activeSample, valid, currentMs]);

  const tone = !valid || !activeSample
    ? ""
    : perspective === "atk"
      ? activeSample[1] >= 0.55
        ? "atk"
        : activeSample[1] <= 0.45
          ? "def"
          : ""
      : activeSample[1] >= 0.55
        ? "def"
        : activeSample[1] <= 0.45
          ? "atk"
          : "";

  let biasText = modelName.toUpperCase() || "MODEL";
  let biasTone = "";
  if (valid && activeSample) {
    const pAtk = perspective === "atk" ? activeSample[1] : 1 - activeSample[1];
    if (activeSample[2]) {
      biasText = pAtk >= 0.5 ? "攻方胜" : "守方胜";
      biasTone = pAtk >= 0.5 ? "atk" : "def";
    } else if (pAtk >= 0.55) {
      biasText = "攻方占优";
      biasTone = "atk";
    } else if (pAtk <= 0.45) {
      biasText = "守方占优";
      biasTone = "def";
    } else {
      biasText = "均势";
    }
  }

  const sourceText =
    loading && !samples.length
      ? "正在读取胜率快照…"
      : !samples.length
        ? emptyMessage || "本回合缺少模型快照"
        : !activeSample
          ? "等待首个快照"
          : stale
            ? "此处缺少模型快照"
            : activeSample[2]
              ? `回合结果 · ${perspective === "atk" ? "攻方" : "守方"}${activeSample[1] >= 0.5 ? "获胜" : "落败"}`
              : `快照 · ${formatClock(activeSample[0])}`;

  const posPct = Math.min(100, Math.max(0, (100 * currentMs) / safeDuration));
  const showDot = Boolean(activeSample && !stale && !(activeSample[2] && currentMs > activeSample[0]));
  const dotTop = activeSample ? `calc(${100 * (1 - activeSample[1])}% + ${24 * activeSample[1] - 16}px)` : "50%";

  // Hover ghost readout (non-intrusive — never pauses playback or alters currentMs)
  const hoverInfo = useMemo(() => {
    if (hoverMs == null) return null;
    const hIdx = atIndex(samples, hoverMs);
    const hSample = hIdx >= 0 ? samples[hIdx] : undefined;
    const hStale = Boolean(hSample && !hSample[2] && hoverMs - hSample[0] > 1500);
    const alive = aliveAtMs(aliveSeries, hoverMs);
    let nearestEvent: ReplayEvent | null = null;
    let bestDelta = 1500;
    for (const ev of keyEvents) {
      const d = Math.abs(ev.action_ms - hoverMs);
      if (d <= bestDelta) {
        bestDelta = d;
        nearestEvent = ev;
      }
    }
    const eventLabel = nearestEvent
      ? nearestEvent.type === "kill" && players
        ? `${players[nearestEvent.actor_id]?.name || "?"} 击杀 ${players[nearestEvent.target_id]?.name || "?"}`
        : eventTypeLabel(nearestEvent.type)
      : null;
    return {
      pct: Math.min(100, Math.max(0, (100 * hoverMs) / safeDuration)),
      ms: hoverMs,
      prob: hSample && !hStale ? `${(hSample[1] * 100).toFixed(1)}%` : "—",
      aliveText: alive ? `${alive.atk}v${alive.def}` : "",
      eventLabel,
    };
  }, [hoverMs, samples, aliveSeries, keyEvents, players, safeDuration]);

  const drawPlot = useCallback(() => {
    const canvas = plotCanvasRef.current;
    if (!canvas) return;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const g = canvas.getContext("2d");
    if (!g) return;
    g.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);

    const padTop = 8;
    const padBot = 16;
    const x = (t: number) => (t / safeDuration) * w;
    const y = (p: number) => padTop + (1 - p) * (h - padTop - padBot);
    const midY = y(0.5);
    const botY = y(0);

    g.fillStyle = "#121519";
    g.fillRect(0, 0, w, h);

    // Time ruler ticks
    const stepMs = safeDuration > 70000 ? 15000 : 10000;
    g.strokeStyle = "rgba(255, 255, 255, 0.05)";
    g.lineWidth = 1;
    g.font = "500 9.5px Cascadia Mono, Consolas, monospace";
    g.fillStyle = "rgba(165, 173, 184, 0.82)";
    for (let t = stepMs; t < safeDuration - 2500; t += stepMs) {
      const gx = Math.round(x(t)) + 0.5;
      g.beginPath();
      g.moveTo(gx, 0);
      g.lineTo(gx, botY);
      g.stroke();
      if (gx + 28 < w) g.fillText(formatClock(t, 0), gx + 3, h - 3.5);
    }

    // Pre-roll clip anchor band
    if (clip && clip.tMs > clip.startMs) {
      const xa = x(clip.startMs);
      const xb = x(clip.tMs);
      g.fillStyle = "rgba(241, 243, 245, 0.08)";
      g.fillRect(xa, 0, Math.max(2, xb - xa), botY);
      g.fillStyle = "rgba(229, 180, 91, 0.76)";
      g.fillRect(xa, 0, Math.max(2, xb - xa), 2);
    }

    // 100%, 50%, 0% rails
    for (const p of [0, 0.5, 1]) {
      const gy = Math.round(y(p)) + 0.5;
      g.strokeStyle = p === 0.5 ? "#505762" : "rgba(255, 255, 255, 0.08)";
      g.setLineDash(p === 0.5 ? [4, 4] : []);
      g.beginPath();
      g.moveTo(0, gy);
      g.lineTo(w, gy);
      g.stroke();
    }
    g.setLineDash([]);

    // Key event ticks
    for (const ev of keyEvents) {
      const ex = Math.round(x(ev.action_ms)) + 0.5;
      const isObj = ev.type !== "kill";
      g.strokeStyle = isObj ? "rgba(229, 180, 91, 0.45)" : "rgba(241, 243, 245, 0.14)";
      g.lineWidth = 1;
      g.beginPath();
      g.moveTo(ex, padTop);
      g.lineTo(ex, botY);
      g.stroke();
      if (isObj) {
        g.save();
        g.translate(ex, padTop + 2);
        g.rotate(Math.PI / 4);
        g.fillStyle = "#e5b45b";
        g.fillRect(-2.5, -2.5, 5, 5);
        g.restore();
      }
    }

    // Turning point vertical callout accents
    for (const tp of turningPoints) {
      const tx = Math.round(x(tp.actionMs)) + 0.5;
      const ty = y(tp.pAfter);
      g.strokeStyle = "rgba(229, 180, 91, 0.5)";
      g.lineWidth = 1;
      g.setLineDash([2, 2]);
      g.beginPath();
      g.moveTo(tx, padTop);
      g.lineTo(tx, botY);
      g.stroke();
      g.setLineDash([]);
      g.fillStyle = "#e5b45b";
      g.beginPath();
      g.arc(tx, ty, 3, 0, Math.PI * 2);
      g.fill();
    }

    if (!samples.length) return;

    // Build honest step segments (break on gaps > 1500ms or terminal)
    const segments: [number, number][][] = [];
    let current: [number, number][] = [];
    let terminalPt: [number, number] | null = null;
    for (const [t, p, terminal] of samples) {
      if (terminal) {
        terminalPt = [t, p];
        if (current.length) segments.push(current);
        current = [];
        break;
      }
      if (current.length && t - current[current.length - 1][0] > MAX_CURVE_GAP_MS) {
        segments.push(current);
        current = [];
      }
      current.push([t, p]);
    }
    if (current.length) segments.push(current);

    const buildStepPath = (seg: [number, number][], closeToMid: boolean) => {
      const path = new Path2D();
      const firstX = x(seg[0][0]);
      if (closeToMid) {
        path.moveTo(firstX, midY);
        path.lineTo(firstX, y(seg[0][1]));
      } else {
        path.moveTo(firstX, y(seg[0][1]));
      }
      for (let i = 1; i < seg.length; i++) {
        const px = x(seg[i][0]);
        path.lineTo(px, y(seg[i - 1][1]));
        path.lineTo(px, y(seg[i][1]));
      }
      if (closeToMid) {
        path.lineTo(x(seg[seg.length - 1][0]), midY);
        path.closePath();
      }
      return path;
    };

    const topColor = perspective === "atk" ? "#e05a52" : "#34b3a0";
    const topFill = perspective === "atk" ? "rgba(224, 90, 82, 0.22)" : "rgba(52, 179, 160, 0.20)";
    const botColor = perspective === "atk" ? "#34b3a0" : "#e05a52";
    const botFill = perspective === "atk" ? "rgba(52, 179, 160, 0.20)" : "rgba(224, 90, 82, 0.22)";

    for (const seg of segments) {
      if (seg.length === 1) {
        g.fillStyle = seg[0][1] >= 0.5 ? topColor : botColor;
        g.beginPath();
        g.arc(x(seg[0][0]), y(seg[0][1]), 2.5, 0, Math.PI * 2);
        g.fill();
        continue;
      }
      const area = buildStepPath(seg, true);
      const stroke = buildStepPath(seg, false);

      g.save();
      g.beginPath();
      g.rect(0, 0, w, midY);
      g.clip();
      g.fillStyle = topFill;
      g.fill(area);
      g.strokeStyle = topColor;
      g.lineWidth = 2.1;
      g.lineJoin = "round";
      g.stroke(stroke);
      g.restore();

      g.save();
      g.beginPath();
      g.rect(0, midY, w, botY - midY + 2);
      g.clip();
      g.fillStyle = botFill;
      g.fill(area);
      g.strokeStyle = botColor;
      g.lineWidth = 2.1;
      g.lineJoin = "round";
      g.stroke(stroke);
      g.restore();
    }

    if (terminalPt) {
      const tx = x(terminalPt[0]);
      const ty = y(terminalPt[1]);
      const lastSeg = segments[segments.length - 1];
      const prevPt = lastSeg?.[lastSeg.length - 1];
      if (prevPt && terminalPt[0] - prevPt[0] <= 1500) {
        g.save();
        g.strokeStyle = "rgba(241, 243, 245, 0.48)";
        g.lineWidth = 1.25;
        g.setLineDash([2, 2]);
        g.beginPath();
        g.moveTo(x(prevPt[0]), y(prevPt[1]));
        g.lineTo(tx, y(prevPt[1]));
        g.lineTo(tx, ty);
        g.stroke();
        g.restore();
      }
      g.save();
      g.translate(tx, ty);
      g.rotate(Math.PI / 4);
      g.fillStyle = "#f1f3f5";
      g.strokeStyle = "#121519";
      g.lineWidth = 1.5;
      g.fillRect(-3.5, -3.5, 7, 7);
      g.strokeRect(-3.5, -3.5, 7, 7);
      g.restore();
    }
  }, [samples, keyEvents, turningPoints, clip, safeDuration, perspective]);

  const drawLife = useCallback(() => {
    const canvas = lifeCanvasRef.current;
    if (!canvas) return;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#121519";
    ctx.fillRect(0, 0, w, h);

    const mid = h / 2;
    const unit = (mid - 1.5) / 5;
    for (let i = 0; i < aliveSeries.length; i++) {
      const cur = aliveSeries[i];
      const nextT = i + 1 < aliveSeries.length ? aliveSeries[i + 1].tMs : safeDuration;
      const x = (w * cur.tMs) / safeDuration;
      const sz = Math.max(1, (w * (nextT - cur.tMs)) / safeDuration + 0.3);
      ctx.fillStyle = "rgba(224, 90, 82, 0.78)";
      ctx.fillRect(x, mid - cur.atk * unit, sz, cur.atk * unit);
      ctx.fillStyle = "rgba(52, 179, 160, 0.78)";
      ctx.fillRect(x, mid + 0.5, sz, cur.def * unit);
    }
    ctx.strokeStyle = "#23272f";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, Math.round(mid) + 0.5);
    ctx.lineTo(w, Math.round(mid) + 0.5);
    ctx.stroke();
  }, [aliveSeries, safeDuration]);

  useEffect(() => {
    drawPlot();
    drawLife();
    const onResize = () => {
      drawPlot();
      drawLife();
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [drawPlot, drawLife]);

  const msFromClientX = (clientX: number): number | null => {
    const canvas = plotCanvasRef.current;
    if (!canvas) return null;
    const box = canvas.getBoundingClientRect();
    if (!box.width) return null;
    const ratio = Math.max(0, Math.min(1, (clientX - box.left) / box.width));
    return Math.round(ratio * safeDuration);
  };

  const seekFromClientX = (clientX: number) => {
    const next = msFromClientX(clientX);
    if (next != null) onSeek(next);
  };

  return (
    <>
      <section className="ts-probability" aria-label={perspective === "atk" ? "攻方胜率" : "守方胜率"}>
        <div key={flashKey} className={`ts-prob-readout ${flashKey > 0 ? "wp-swing-flash" : ""}`}>
          <div className="ts-prob-title-row">
            <h2>
              <strong style={{ color: perspective === "atk" ? "var(--atk)" : "var(--def)" }}>
                {perspective === "atk" ? attackerTag : defenderTag}
              </strong>
              {perspective === "atk" ? "攻方胜率" : "守方胜率"}
            </h2>
            <span className={`ts-prob-bias ${biasTone}`}>{biasText}</span>
          </div>
          <output className={tone} aria-live="off">
            {probText}
          </output>
          <small title={sourceText}>{sourceText}</small>
        </div>

        <div className="ts-prob-axis" aria-hidden="true">
          <span>100%</span>
          <span>50%</span>
          <span>0%</span>
        </div>

        <div className="ts-prob-plot">
          <canvas
            ref={plotCanvasRef}
            aria-label={`${modelName || "模型"} ${perspective === "atk" ? "攻方" : "守方"}胜率，按最近快照显示。可点击或拖动定位。`}
            onPointerDown={e => {
              e.currentTarget.setPointerCapture?.(e.pointerId);
              draggingRef.current = true;
              onPauseForScrub?.();
              seekFromClientX(e.clientX);
            }}
            onPointerMove={e => {
              const hovered = msFromClientX(e.clientX);
              setHoverMs(hovered);
              if (draggingRef.current && hovered != null) onSeek(hovered);
            }}
            onPointerLeave={() => {
              if (!draggingRef.current) setHoverMs(null);
            }}
            onPointerUp={() => {
              if (!draggingRef.current) return;
              draggingRef.current = false;
              onSeekCommit?.();
            }}
            onPointerCancel={() => {
              draggingRef.current = false;
            }}
          />

          {/* Smart Turning-Point Markers (Top-2 |ΔWP|) */}
          {turningPoints.map((tp, idx) => {
            const leftPct = Math.min(96, Math.max(4, (100 * tp.actionMs) / safeDuration));
            const pp = tp.deltaView * 100;
            const sign = pp > 0 ? "+" : "";
            const shared = tp.sharedCount && tp.sharedCount > 1 ? tp.sharedCount : 0;
            const sharedNote = shared ? `（同快照窗口 ${shared} 个事件共同变化）` : "";
            return (
              <button
                key={`${tp.actionMs}-${idx}`}
                type="button"
                className={`ts-tp-badge ${pp >= 0 ? "pos" : "neg"}`}
                style={{ left: `${leftPct}%` }}
                title={`转折点 ${formatClock(tp.actionMs)}：${eventTypeLabel(tp.event.type)} (${sign}${pp.toFixed(0)}%)${sharedNote}，点击提前 4s 预播`}
                onClick={e => {
                  e.stopPropagation();
                  onPauseForScrub?.();
                  onSeek(Math.max(0, tp.actionMs - 4000));
                  onSeekCommit?.();
                }}
              >
                {sign}{pp.toFixed(0)}%{shared ? ` ×${shared}` : ""}
              </button>
            );
          })}

          {/* Non-intrusive Hover Ghost Crosshair & Telemetry Pill */}
          {hoverInfo && !draggingRef.current && (
            <div
              className="ts-prob-ghost"
              style={{ left: `${hoverInfo.pct}%` }}
              aria-hidden="true"
            >
              <div
                className={`ts-prob-ghost-tip ${hoverInfo.pct > 76 ? "align-right" : hoverInfo.pct < 24 ? "align-left" : ""}`}
              >
                <span className="ts-mono">{formatClock(hoverInfo.ms)}</span>
                <b>{hoverInfo.prob}</b>
                {hoverInfo.aliveText && <span className="ghost-alive">{hoverInfo.aliveText}</span>}
                {hoverInfo.eventLabel && <span className="ghost-ev">{hoverInfo.eventLabel}</span>}
              </div>
            </div>
          )}

          <i
            className="ts-prob-cursor"
            style={{ left: `clamp(0px, ${posPct}%, calc(100% - 2px))` }}
            aria-hidden="true"
          >
            <b hidden={!showDot} style={{ top: dotTop }} />
          </i>
        </div>
      </section>

      <div className="ts-track-row">
        <span>行动时钟</span>
        <input
          type="range"
          aria-label="行动时间，毫秒"
          min={0}
          max={safeDuration}
          step={50}
          value={Math.min(safeDuration, Math.round(currentMs))}
          aria-valuetext={formatClock(currentMs)}
          onChange={e => {
            onPauseForScrub?.();
            onSeek(Number(e.target.value));
          }}
          onPointerUp={() => onSeekCommit?.()}
        />
      </div>

      <div className="ts-track-row">
        <span>事件 / 预播</span>
        <div className="ts-track-body">
          {clip && clip.tMs > clip.startMs && (
            <span
              className="bracket"
              style={{
                left: `${(100 * clip.startMs) / safeDuration}%`,
                width: `${(100 * Math.max(0, clip.tMs - clip.startMs)) / safeDuration}%`,
              }}
            />
          )}
          {trackEvents.map((ev, idx) => (
            <i
              key={`${ev.action_ms}-${ev.type}-${idx}`}
              className={ev.type === "ability" ? "cast" : ev.type === "kill" ? "" : "key"}
              title={`${formatClock(ev.action_ms)} ${eventTypeLabel(ev.type)}`}
              style={{ left: `${(100 * ev.action_ms) / safeDuration}%` }}
            />
          ))}
          <i className="tick" style={{ left: `${posPct}%` }} />
        </div>
      </div>

      <div className="ts-track-row">
        <span>双方存活</span>
        <canvas
          ref={lifeCanvasRef}
          className="ts-life-line"
          aria-label="攻守双方存活人数随时间变化"
        />
      </div>
    </>
  );
}
