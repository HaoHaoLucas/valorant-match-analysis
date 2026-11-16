import { lazy, Suspense, useCallback, useEffect, useState } from "react";
import { Tabs, tabPanelProps } from "../components/Tabs";
import { readQuery, queryUrl, type QueryChangeHandler, type QueryChangeOptions, type ResearchQuery } from "../lib/workspace";

const PlayerWpa = lazy(() => import("./PlayerWpa").then(module => ({ default: module.PlayerWpa })));
const PlayerStats = lazy(() => import("./PlayerStats").then(module => ({ default: module.PlayerStats })));

function savedSources(): Record<string, ResearchQuery> {
  try {
    const stored = JSON.parse(sessionStorage.getItem("fieldwork.player-sources") || "{}");
    return Object.fromEntries(["vlr", "rib"].filter(source => stored[source] && typeof stored[source] === "object")
      .map(source => [source, readQuery(queryUrl({ ...stored[source], view: "player", source }))]));
  } catch { return {}; }
}

/** Source IDs are independent. Never carry a selected VLR player into RIB WPA. */
export function PlayerResearch({ initial, onQueryChange, onOpenReplay }: {
  initial: ResearchQuery;
  onQueryChange: QueryChangeHandler;
  onOpenReplay: (mapId: string, roundNum: number) => void;
}) {
  const [source, setSource] = useState(initial.source === "rib" || (!initial.source && initial.player) ? "rib" : "vlr");
  const [queries, setQueries] = useState<Record<string, ResearchQuery>>(() => ({
    ...savedSources(),
    [initial.source === "rib" || (!initial.source && initial.player) ? "rib" : "vlr"]: initial,
  }));
  useEffect(() => { try { sessionStorage.setItem("fieldwork.player-sources", JSON.stringify(queries)); } catch { /* Session recovery is optional. */ } }, [queries]);
  const changed = useCallback((q: ResearchQuery, options?: QueryChangeOptions) => {
    const next: ResearchQuery = { ...q, view: "player", source };
    if (source === "vlr") delete next.player;
    else delete next.vlr_player;
    setQueries(old => ({ ...old, [source]: next }));
    onQueryChange(next, options);
  }, [source, onQueryChange]);
  return <div>
    <Tabs label="选手研究方式" value={source} items={[{ value: "vlr", label: "比赛表现" }, { value: "rib", label: "回合影响" }]} onValueChange={value => {
      if (value === source) return;
      setSource(value);
      onQueryChange({ ...(queries[value] || {}), view: "player", source: value }, { history: "push", scroll: "top" });
    }}/>
    <p className="mb-5 mt-3 text-[12px] leading-relaxed text-text-2">比赛表现来自 VLR 比赛记分板，回合影响来自 rib.gg 回放。两个视图分别选择选手与比赛范围。</p>
    <Suspense fallback={<div className="py-8 text-text-2" role="status">正在加载选手研究…</div>}>
      <div {...tabPanelProps("选手研究方式", "vlr", source)}>{source === "vlr" && <PlayerStats initial={queries.vlr || {}} onQueryChange={changed}/>}</div>
      <div {...tabPanelProps("选手研究方式", "rib", source)}>{source === "rib" && <PlayerWpa initial={queries.rib || {}} onQueryChange={changed} onOpenReplay={onOpenReplay}/>}</div>
    </Suspense>
  </div>;
}
