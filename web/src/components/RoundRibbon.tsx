import { useCallback, useEffect, useRef, useState } from "react";
import { formatRoundNum } from "../lib/display";

export type RoundRibbonItem = {
  roundNum: number;
  won: boolean;
  winnerLabel?: string;
  inSample?: boolean;
};

export function RoundRibbon({
  rounds,
  activeRound,
  onSelect,
  teamALabel = "A",
  teamBLabel = "B",
  roundWinners,
}: {
  rounds: RoundRibbonItem[];
  activeRound?: number | null;
  onSelect: (roundNum: number) => void;
  teamALabel?: string;
  teamBLabel?: string;
  roundWinners?: Map<number, "A" | "B">;
}) {
  const scrollerRef = useRef<HTMLDivElement>(null);
  const [overflow, setOverflow] = useState({ left: false, right: false });

  const updateOverflow = useCallback(() => {
    const el = scrollerRef.current;
    if (!el) return;
    const left = el.scrollLeft > 4;
    const right = el.scrollLeft + el.clientWidth < el.scrollWidth - 4;
    setOverflow(prev => (prev.left === left && prev.right === right ? prev : { left, right }));
  }, []);

  useEffect(() => {
    const scroller = scrollerRef.current;
    if (!scroller) return;
    if (activeRound != null) {
      const active = scroller.querySelector<HTMLElement>(".ts-round-tile.current");
      if (active && scroller.scrollWidth > scroller.clientWidth) {
        const box = scroller.getBoundingClientRect();
        const tile = active.getBoundingClientRect();
        const target = scroller.scrollLeft + (tile.left - box.left) - (box.width - tile.width) / 2;
        const clamped = Math.max(0, Math.min(scroller.scrollWidth - scroller.clientWidth, Math.round(target)));
        const reduced =
          typeof window !== "undefined" &&
          window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
        if (typeof scroller.scrollTo === "function" && !reduced) {
          scroller.scrollTo({ left: clamped, behavior: "smooth" });
        } else {
          scroller.scrollLeft = clamped;
        }
      }
    }
    updateOverflow();
  }, [activeRound, rounds.length, updateOverflow]);

  useEffect(() => {
    const scroller = scrollerRef.current;
    if (!scroller) return;
    updateOverflow();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => updateOverflow());
    ro.observe(scroller);
    return () => ro.disconnect();
  }, [updateOverflow]);

  const halves = [
    { label: "上半场", list: rounds.filter(r => r.roundNum <= 12) },
    { label: "下半场", list: rounds.filter(r => r.roundNum > 12 && r.roundNum <= 24) },
    { label: "加时", list: rounds.filter(r => r.roundNum > 24) },
  ].filter(h => h.list.length > 0);

  return (
    <div
      className={`ts-round-ribbon-wrap ${overflow.left ? "has-left" : ""} ${overflow.right ? "has-right" : ""}`}
    >
      <div className="ts-round-ribbon" ref={scrollerRef} onScroll={updateOverflow}>
        {halves.map(half => {
          let aWins = 0;
          let bWins = 0;
          for (const r of half.list) {
            const w = roundWinners?.get(r.roundNum);
            if (w === "A") aWins++;
            else if (w === "B") bWins++;
            else if (r.won) aWins++;
            else bWins++;
          }
          return (
            <div className="ts-half-group" key={half.label}>
              <span className="ts-half-tag" title={`${teamALabel} : ${teamBLabel}`}>
                {half.label}
                <b>
                  {aWins}:{bWins}
                </b>
              </span>
              {half.list.map(r => {
                const inSample = r.inSample !== false;
                const isCur = activeRound === r.roundNum;
                const isPistol = r.roundNum === 1 || r.roundNum === 13;
                const cls = [
                  "ts-round-tile",
                  inSample ? (r.won ? "win" : "loss") : "excluded",
                  isPistol ? "pistol" : "",
                  isCur ? "current" : "",
                ]
                  .filter(Boolean)
                  .join(" ");
                return (
                  <button
                    key={r.roundNum}
                    type="button"
                    className={cls}
                    aria-current={isCur ? "step" : undefined}
                    aria-label={`${formatRoundNum(r.roundNum)}${r.winnerLabel ? ` · ${r.winnerLabel} 胜` : ""}`}
                    title={`${formatRoundNum(r.roundNum)}${r.winnerLabel ? ` · ${r.winnerLabel} 胜` : ""}${isPistol ? " · 手枪局" : ""}`}
                    onClick={() => onSelect(r.roundNum)}
                  >
                    {r.roundNum}
                  </button>
                );
              })}
            </div>
          );
        })}
      </div>
    </div>
  );
}
