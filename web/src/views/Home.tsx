import { useEffect, useState } from "react";
import { ArrowRight, Map, Users, UserRound, ChartNoAxesCombined } from "lucide-react";
import { api, type TeamRow, type TeamMapRow } from "../api";
import { readRecent, type ResearchQuery } from "../lib/workspace";
import { mapName } from "../lib/display";

export function Home({ initial, navigate }: { initial: ResearchQuery; navigate: (q: ResearchQuery) => void }) {
  const [teams, setTeams] = useState<TeamRow[]>([]), [maps, setMaps] = useState<TeamMapRow[]>([]);
  const [team, setTeam] = useState(initial.team || ""), [map, setMap] = useState(initial.map || "");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true), [retry, setRetry] = useState(0);
  useEffect(() => {
    const ctrl = new AbortController(); setError("");
    api.teams(ctrl.signal).then(rows => { setTeams(rows); setTeam(t => rows.some(r => r.name === t) ? t : rows[0]?.name || ""); if (!rows.length) setLoading(false); })
      .catch(e => { if (!ctrl.signal.aborted) { setError(e.message); setLoading(false); } });
    return () => ctrl.abort();
  }, [retry]);
  useEffect(() => {
    if (!team) return;
    const ctrl = new AbortController(); setLoading(true); setMaps([]);
    api.teamMaps(team, ctrl.signal).then(rows => { setMaps(rows); setMap(m => rows.some(r => r.map_name === m) ? m : rows[0]?.map_name || ""); })
      .catch(e => { if (!ctrl.signal.aborted) setError(e.message); }).finally(() => { if (!ctrl.signal.aborted) setLoading(false); });
    return () => ctrl.abort();
  }, [team, retry]);
  const start = (view: string, panel = "overview") => navigate({ view, ...(view === "player" ? { source: "vlr" } : view === "replay" ? {} : { team, ...(view === "team" ? { map, panel, last_n: "10" } : {}) }) });
  return <div className="fw-home">
    <header className="fw-home-heading fw-page-header"><div><span className="eyebrow">FIELDWORK / 工作台</span><h1>战队研究室</h1><p>查看战队与选手表现，定位比赛中的关键回合。</p></div><div className="fw-season"><b>26</b><span>赛季研究空间<small>VCT / VCL</small></span></div></header>
    <section className="fw-start">
      <form onSubmit={e => { e.preventDefault(); start("team"); }}><span className="eyebrow">战队分析</span><h2>选择战队与地图</h2><p>进入分析后，可按比赛时间、对手和攻防筛选。</p>
        <div className="fw-home-fields"><label>研究战队<select aria-label="研究战队" value={team} onChange={e => setTeam(e.target.value)} disabled={!teams.length}>{!teams.length && <option>暂无可用战队</option>}{teams.map(t => <option key={t.name}>{t.name}</option>)}</select></label><label>地图<select aria-label="研究地图" value={map} disabled={loading || !maps.length} onChange={e => setMap(e.target.value)}>{!maps.length && <option value="">{loading ? "加载中…" : "暂无地图"}</option>}{maps.map(m => <option key={m.map_name} value={m.map_name}>{mapName(m.map_name)}</option>)}</select></label></div>
        <button className="fw-primary" disabled={loading || !team || !map}>进入战队研究 <ArrowRight size={17}/></button><span className="fw-form-note">数据来自 rib.gg 回放</span>
        {error && <p role="alert">{error} <button type="button" onClick={() => setRetry(x => x + 1)}>重新加载</button></p>}
      </form>
      <div className="fw-atlas"><span>空间观察</span>{map && <img src={`/minimaps/${map}.png`} alt={`${mapName(map)} 地图底图`} onError={e => { e.currentTarget.style.visibility = "hidden"; }} onLoad={e => { e.currentTarget.style.visibility = "visible"; }}/>}<div><strong>{mapName(map) || "选择研究地图"}</strong><small>观察 · 定位 · 验证</small></div></div>
    </section>
    <div className="fw-home-lower"><section><h2>从一个具体问题开始</h2>{[
      { icon: Map, title: "他们如何占据地图？", detail: "站位热图、存活筛选与阵型", view: "team", panel: "spatial", label: "空间观察" },
      { icon: Users, title: "选手最近表现如何？", detail: "赛事与日期筛选、比赛近况、特工表现", view: "player", label: "选手研究" },
      { icon: ChartNoAxesCombined, title: "关键变化发生在哪一刻？", detail: "胜率变化、回合事件与模型", view: "replay", label: "回合复盘" },
    ].map((r, i) => <button className="fw-path" key={r.label} disabled={r.view === "team" && (loading || !map)} onClick={() => start(r.view, r.panel)}><span>0{i + 2}</span><r.icon size={19}/><div><strong>{r.title}</strong><small>{r.detail}</small></div><em>{r.label}</em><ArrowRight size={16}/></button>)}</section>
    <section className="fw-recent"><h2>继续研究</h2>{readRecent().length ? readRecent().map((r, i) => {
      const Icon = r.query.view === "player" ? UserRound : r.query.view === "team" ? Users : ChartNoAxesCombined;
      return <button className="fw-path" key={i} onClick={() => navigate(r.query)}><Icon size={20}/><div><strong>{r.title || r.query.team || (r.query.view === "player" ? "选手研究" : "回合复盘")}</strong><small>{r.summary || (r.query.view === "team" && r.query.map ? mapName(r.query.map) : "继续查看已保存的筛选")} · {new Date(r.at).toLocaleDateString("zh-CN")}</small></div><ArrowRight size={16}/></button>;
    }) : <div className="fw-no-history"><Map size={26}/><p>还没有研究记录</p><small>开始研究后，会在这里保留最近三个入口。</small></div>}</section></div>
    <footer className="fw-home-foot">以比赛为依据 <span>VLR 比赛统计 · rib.gg 二维回放 · 2026</span></footer>
  </div>;
}
