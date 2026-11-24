import { useEffect, useRef } from "react";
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
  /** Optional map of roundNum -> "A" | "B" for half score tags */
  roundWinners?: Map<number, "A" | "B">;
}) {
  const scrollerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const scroller = scrollerRef.current;
    if (!scroller || activeRound == null) return;
    const active = scroller.querySelector<HTMLElement>(".ts-round-tile.current");
    if (!active || scroller.scrollWidth <= scroller.clientWidth) return;
    const box = scroller.getBoundingClientRect();
    const tile = active.getBoundingClientRect();
    const target = scroller.scrollLeft + (tile.left - box.left) - (box.width - tile.width) / 2;
    scroller.scrollLeft = Math.max(0, Math.min(scroller.scrollWidth - scroller.clientWidth, Math.round(target)));
  }, [activeRound, rounds.length]);

  const halves = [
    { label: "上半场", list: rounds.filter(r => r.roundNum <= 12) },
    { label: "下半场", list: rounds.filter(r => r.roundNum > 12 && r.roundNum <= 24) },
    { label: "加时", list: rounds.filter(r => r.roundNum > 24) },
  ].filter(h => h.list.length > 0);

  return (
    <div className="ts-round-ribbon" ref={scrollerRef}>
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
                  aria-label={`${formatRoundNum(r.roundNum)}${r.winnerLabel ? ` · ${r.winnerLabel} 赢局` : ""}`}
                  title={`${formatRoundNum(r.roundNum)}${r.winnerLabel ? ` · ${r.winnerLabel} 赢局` : ""}${isPistol ? "（手枪局）" : ""}`}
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
  );
}
