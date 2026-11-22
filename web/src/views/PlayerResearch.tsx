import { lazy, Suspense, useCallback, useEffect, useState } from "react";
import { tabPanelProps } from "../components/Tabs";
import type { EvidenceDrawerReturn, FilmClipRef, ObservationSnapshot } from "../lib/studioStore";
import {
  readQuery,
  queryUrl,
  type QueryChangeHandler,
  type QueryChangeOptions,
  type ResearchQuery,
} from "../lib/workspace";

const PlayerWpa = lazy(() => import("./PlayerWpa").then(module => ({ default: module.PlayerWpa })));
const PlayerStats = lazy(() => import("./PlayerStats").then(module => ({ default: module.PlayerStats })));

function savedSources(): Record<string, ResearchQuery> {
  try {
    const stored = JSON.parse(sessionStorage.getItem("fieldwork.player-sources") || "{}");
    return Object.fromEntries(
      ["vlr", "rib"]
        .filter(source => stored[source] && typeof stored[source] === "object")
        .map(source => [source, readQuery(queryUrl({ ...stored[source], view: "player", source }))]),
    );
  } catch {
    return {};
  }
}

/** Source IDs are independent. Never carry a selected VLR player into RIB WPA. */
export function PlayerResearch({
  initial,
  onQueryChange,
  onOpenReplay,
  onLaunchFilm,
  restoreEvidence,
  onRestoreEvidenceConsumed,
}: {
  initial: ResearchQuery;
  onQueryChange: QueryChangeHandler;
  onOpenReplay: (mapId: string, roundNum: number, eventTime?: number) => void;
  onLaunchFilm?: (
    clips: FilmClipRef[],
    index: number,
    snapshot: ObservationSnapshot,
    options?: {
      ms?: number;
      clipMode?: boolean;
      sourceLabel?: string;
      evidenceReturn?: EvidenceDrawerReturn | null;
    },
  ) => void;
  restoreEvidence?: EvidenceDrawerReturn | null;
  onRestoreEvidenceConsumed?: () => void;
}) {
  const [source, setSource] = useState(
    initial.source === "rib" || (!initial.source && initial.player) ? "rib" : "vlr",
  );
  const [queries, setQueries] = useState<Record<string, ResearchQuery>>(() => ({
    ...savedSources(),
    [initial.source === "rib" || (!initial.source && initial.player) ? "rib" : "vlr"]: initial,
  }));

  useEffect(() => {
    try {
      sessionStorage.setItem("fieldwork.player-sources", JSON.stringify(queries));
    } catch {
      /* Session recovery is optional. */
    }
  }, [queries]);

  const changed = useCallback(
    (q: ResearchQuery, options?: QueryChangeOptions) => {
      const next: ResearchQuery = { ...q, view: "player", source };
      if (source === "vlr") {
        delete next.player;
        delete next.compare;
      } else {
        delete next.vlr_player;
        delete next.compare_vlr;
      }
      setQueries(old => ({ ...old, [source]: next }));
      onQueryChange(next, options);
    },
    [source, onQueryChange],
  );

  const switchSource = (value: "vlr" | "rib") => {
    if (value === source) return;
    setSource(value);
    onQueryChange(
      { ...(queries[value] || {}), view: "player", source: value },
      { history: "push", scroll: "top" },
    );
  };

  return (
    <main>
      <header className="ts-sheet-head">
        <div>
          <div className="ts-sheet-kicker">PLAYER SCOUTING</div>
          <h1>选手档案</h1>
          <p>
            比赛表现来自 VLR.gg 比赛记分板，回合影响与残局证据来自 rib.gg 二维回放；两个来源的选手 ID 相互独立。
          </p>
        </div>
      </header>

      <div className="ts-tabs" role="tablist" aria-label="选手研究方式">
        <button
          type="button"
          role="tab"
          className={`ts-tab ${source === "vlr" ? "active" : ""}`}
          aria-selected={source === "vlr"}
          onClick={() => switchSource("vlr")}
        >
          比赛表现 · VLR.gg
        </button>
        <button
          type="button"
          role="tab"
          className={`ts-tab ${source === "rib" ? "active" : ""}`}
          aria-selected={source === "rib"}
          onClick={() => switchSource("rib")}
        >
          回合影响与残局 · rib.gg
        </button>
      </div>

      <Suspense fallback={<div className="ts-pane-pad ts-tiny" role="status">正在加载选手档案…</div>}>
        <div {...tabPanelProps("选手研究方式", "vlr", source)}>
          {source === "vlr" && <PlayerStats initial={queries.vlr || {}} onQueryChange={changed} />}
        </div>
        <div {...tabPanelProps("选手研究方式", "rib", source)}>
          {source === "rib" && (
            <PlayerWpa
              initial={queries.rib || {}}
              onQueryChange={changed}
              onOpenReplay={onOpenReplay}
              onLaunchFilm={onLaunchFilm}
              restoreEvidence={restoreEvidence}
              onRestoreEvidenceConsumed={onRestoreEvidenceConsumed}
            />
          )}
        </div>
      </Suspense>
    </main>
  );
}
