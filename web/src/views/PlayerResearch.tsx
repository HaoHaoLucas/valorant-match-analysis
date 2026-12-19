import { lazy, Suspense, useCallback, useEffect, useState } from "react";
import { tabPanelProps } from "../components/Tabs";
import { Skeleton } from "../components/ui/skeleton";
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

  const switchSource = (value: "vlr" | "rib", seed?: ResearchQuery) => {
    if (value === source && !seed) return;
    const nextQ: ResearchQuery = { ...(seed || queries[value] || {}), view: "player", source: value };
    setSource(value);
    setQueries(old => ({ ...old, [value]: nextQ }));
    onQueryChange(nextQ, { history: "push", scroll: "top" });
  };

  return (
    <main className="ts-sheet">
      <header className="ts-ed-head">
        <div>
          <div className="ts-ed-meta">
            <span>{source === "vlr" ? "VLR · 比赛记分板" : "RIB · 二维回放"}</span>
          </div>
          <div className="ts-ed-title-row">
            <h1>选手</h1>
          </div>
        </div>
        <div className="ts-tabs">
          <div className="ts-tabs-list" role="tablist" aria-label="选手研究方式">
            <button
              type="button"
              role="tab"
              className={`ts-tab ${source === "vlr" ? "active" : ""}`}
              aria-selected={source === "vlr"}
              onClick={() => switchSource("vlr")}
            >
              比赛表现
            </button>
            <button
              type="button"
              role="tab"
              className={`ts-tab ${source === "rib" ? "active" : ""}`}
              aria-selected={source === "rib"}
              onClick={() => switchSource("rib")}
            >
              回合影响
            </button>
          </div>
        </div>
      </header>

      <Suspense
        fallback={
          <div className="ts-pane-pad" role="status" aria-label="正在加载选手数据" style={{ display: "grid", gap: 14 }}>
            <Skeleton className="h-12 w-full" />
            <Skeleton className="h-56 w-full" />
          </div>
        }
      >
        <div {...tabPanelProps("选手研究方式", "vlr", source)}>
          {source === "vlr" && (
            <PlayerStats
              initial={queries.vlr || {}}
              onQueryChange={changed}
              onJumpToRib={ribId => switchSource("rib", { player: ribId })}
            />
          )}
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
              onJumpToVlr={vlrId => switchSource("vlr", { vlr_player: String(vlrId) })}
            />
          )}
        </div>
      </Suspense>
    </main>
  );
}
