(() => {
"use strict";
const app=document.getElementById("app"),dialog=document.getElementById("evidence-dialog");
const esc=v=>String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const routes=["home","team","spatial","player","replay"];
const labels={home:"工作台",team:"战队研究",spatial:"空间观察",player:"选手研究",replay:"回合复盘"};
const defaults={route:"home",team:"Wolves Esports",map:"sunset",side:"atk",lastN:"10",tier:"VCT",opponent:"",dateFrom:"",dateTo:"",mode:"scout",section:"overview",time:30,viewMode:"heat",radius:2.4,selected:[0,1,2,3,4],alive:"all",requireAlive:false,formation:"all",lineup:"1",showAll:false,advanced:false,player:"north",round:14,uiStatus:"normal",sampleResult:"all",from:"home",cursor:58};
let state=structuredClone(defaults),source=null,toastTimer=null,dialogOpener=null;
function normalize(s){
 s={...defaults,...s};if(!routes.includes(s.route))s.route="home";
 if(!["sunset","haven"].includes(s.map))s.map="sunset";
 if(s.mode==="review")s.mode="self";if(!["self","scout"].includes(s.mode))s.mode="scout";
 if(!["overview","tempo","situations","samples"].includes(s.section))s.section="overview";
 if(!["normal","loading","empty","error"].includes(s.uiStatus))s.uiStatus="normal";
 if(!["all","atk","def"].includes(s.side))s.side="atk";
 if(!["all","0","1","2","3","4","5"].includes(s.alive))s.alive="all";
 s.selected=Array.isArray(s.selected)?[...new Set(s.selected.filter(v=>Number.isInteger(v)&&v>=0&&v<5))]:[0,1,2,3,4];
 s.time=Math.min(120,Math.max(0,Number(s.time)||0));s.round=Math.min(24,Math.max(1,Number(s.round)||1));
 s.cursor=Math.min(98,Math.max(0,Number(s.cursor)||0));s.radius=Math.min(5,Math.max(1,Number(s.radius)||2.4));
 if(!["heat","dots"].includes(s.viewMode))s.viewMode="heat";
 return s;
}
function readUrl(){
 const params=new URLSearchParams(location.hash.slice(1)),s={...defaults};
 for(const [k,v] of params){if(k==="view"){s.route=v;continue;}if(k==="selected"){s.selected=v?v.split(",").map(Number):[];continue;}if(["advanced","requireAlive","showAll","playerFilters"].includes(k)){s[k]=v==="true";continue;}if(k in defaults||/^(player|replay)/.test(k))s[k]=v;}
 return normalize(s);
}
function writeHistory(push=false,scrollY=window.scrollY){
 const q=new URLSearchParams();q.set("view",state.route);
 for(const [k,v] of Object.entries(state)){if(k==="route"||k==="uiStatus"||v===undefined||v===null)continue;if(JSON.stringify(v)===JSON.stringify(defaults[k]))continue;q.set(k,Array.isArray(v)?v.join(","):String(v));}
 const record={fieldwork:true,state:structuredClone(state),source:source?structuredClone(source):null,scrollY};
 history[push?"pushState":"replaceState"](record,"","#"+q.toString());
}
const icon=name=>window.FWIcons?.[name]||'<span aria-hidden="true">◇</span>';
function shell(){
 app.innerHTML=`<aside class="sidebar"><button class="brand" data-nav="home" aria-label="FIELDWORK 工作台"><span class="brand-symbol">${icon("brand")}</span><div><b>FIELDWORK</b><small>战队研究室</small></div></button><div class="nav-label">研究空间</div><nav aria-label="主导航">${routes.map(route=>`<button class="nav-item ${route==="spatial"?"nested":""}" data-nav="${route}" title="${labels[route]}">${icon(route)}<span>${labels[route]}</span></button>`).join("")}</nav><div class="sidebar-foot"><button class="nav-item" data-shell-action="coverage" title="数据与口径">${icon("data")}<span>数据与口径</span></button><button class="nav-item" data-shell-action="guide" title="设计导览">${icon("guide")}<span>设计导览</span></button><p>VCT / VCL · 2026<br>rib.gg 2D replay<br>FIELDWORK 为设计暂定名</p></div></aside><div class="shell"><header class="topbar"><div class="breadcrumb"></div><div class="top-actions"><button class="icon-control mobile-data" data-shell-action="coverage" aria-label="数据与口径" title="数据与口径">${icon("data")}</button><span class="design-tag"><i></i>设计原型 · 演示数据</span><select class="prototype-state" aria-label="界面状态预览" data-shell-field="uiStatus"><option value="normal">正常状态</option><option value="loading">加载状态</option><option value="empty">无样本状态</option><option value="error">错误状态</option></select></div></header><main class="content" id="view" tabindex="-1"></main></div>`;
}
function statePreview(){
 const variants={empty:["没有符合条件的样本","当前研究范围已保留。扩大日期范围、切换攻防或清除对手条件后，可以继续分析。","重置筛选并返回"],error:["数据暂时未能加载","研究条件已保留。重试不会丢失战队、地图与来源上下文。","重新加载"],loading:["正在准备分析样本","先保留研究范围和页面结构，数据就绪后再填入图表。","结束加载演示"]},v=variants[state.uiStatus];
 return `<div class="state-panel" role="${state.uiStatus==="error"?"alert":"status"}">${state.uiStatus==="loading"?'<div class="loading-bar"></div>':'<div class="state-glyph">◎</div>'}<h2>${v[0]}</h2><p>${v[1]}</p><button class="btn" data-shell-action="normal-state">${v[2]}</button><small class="muted" style="font-size:11px;margin-top:18px">状态设计预览</small></div>`;
}
function render(){
 window.TeamViews?.stop?.();
 app.querySelectorAll("[data-nav]").forEach(b=>{const active=b.dataset.nav===state.route;b.classList.toggle("active",active);if(active)b.setAttribute("aria-current","page");else b.removeAttribute("aria-current");});
 app.querySelector(".breadcrumb").innerHTML=`<span>研究空间</span><span>/</span><b>${labels[state.route]}</b>${["team","spatial"].includes(state.route)?`<span class="context-crumb">/ ${esc(state.map.toUpperCase())}</span>`:""}`;
 app.querySelector("[data-shell-field]").value=state.uiStatus;
 const old=document.getElementById("view"),root=old.cloneNode(false);old.replaceWith(root);
 if(state.uiStatus!=="normal")root.innerHTML=statePreview();
 else if(state.route==="home")root.innerHTML=window.HomeView.render(state);
 else if(["team","spatial"].includes(state.route))root.innerHTML=window.TeamViews.render(state);
 else root.innerHTML=window.AnalysisViews[state.route](state);
 root.querySelector('.hv-research-form [name="research-team"]')?.setAttribute('aria-label','研究战队'); root.insertAdjacentHTML("beforeend",'<footer class="global-foot"><span>设计原型 / 数值、选手与站位为演示样本；未连接真实分析数据。</span><a href="../WORKBENCH_DESIGN.md" target="_blank">完整设计案与功能映射 ↗</a></footer>');
 if(state.uiStatus==="normal"){
 if(state.route==="home")window.HomeView.bind(root,state,api);
 if(["team","spatial"].includes(state.route))window.TeamViews.bind(root,state,api);
 if(["player","replay"].includes(state.route))window.AnalysisViews.bind(root,state,api);
 }
 document.title=labels[state.route]+" · FIELDWORK 设计原型";
}
function navigate(route,patch={}){
 if(!routes.includes(route))return;
 writeHistory(false);
 if(route==="replay"&&state.route!=="replay")source={state:structuredClone(state),scrollY:window.scrollY};
 const from=state.route;
 state=normalize({...state,...patch,route,uiStatus:"normal"});
 if(route==="replay"&&from!=="replay"){state.from=from;state.replayMap=state.map.charAt(0).toUpperCase()+state.map.slice(1);}
 writeHistory(true,0);render();window.scrollTo(0,0);document.getElementById("view").focus({preventScroll:true});
}
function update(patch){
 const focus=document.activeElement,selector=focus?.hasAttribute("data-av-search")?"[data-av-search]":focus?.hasAttribute("data-av-action")?'[data-av-action="'+focus.dataset.avAction+'"]':focus?.hasAttribute("data-tm-field")?'[data-tm-field="'+focus.dataset.tmField+'"]':focus?.hasAttribute("data-av-field")?'[data-av-field="'+focus.dataset.avField+'"]':focus?.hasAttribute("data-av-cursor")?"[data-av-cursor]":null;
 let start=null,end=null;try{start=focus.selectionStart;end=focus.selectionEnd;}catch{}
 state=normalize({...state,...patch});writeHistory();render();
 if(selector){const next=document.querySelector(selector);next?.focus({preventScroll:true});if(start!==null)try{next.setSelectionRange(start,end);}catch{}}
}
function returnToSource(){
 if(source){const saved=source;state=normalize(saved.state);source=null;writeHistory(true,saved.scrollY);render();window.scrollTo(0,saved.scrollY);}
 else navigate(["home","team","spatial","player"].includes(state.from)?state.from:"home");
}
function toast(message){const el=document.getElementById("toast");clearTimeout(toastTimer);el.textContent=message;el.classList.add("visible");toastTimer=setTimeout(()=>el.classList.remove("visible"),6500);}
function showDialog(title,subtitle,body){
 dialogOpener=document.activeElement;
 dialog.innerHTML=`<header class="dialog-head"><div><span class="section-eyebrow">FIELDWORK / 研究上下文</span><h2 id="dialog-title">${esc(title)}</h2><p>${esc(subtitle)}</p></div><button class="dialog-close" data-close aria-label="关闭">${icon("close")}</button></header><div class="dialog-body">${body}</div>`;
 if(!dialog.open)dialog.showModal();
}
function roundRows(){return [14,7,19,3,11].map((round,i)=>({round,opponent:state.opponent||["Titan Esports Club","Trace Esports","JD Gaming"][i%3],date:"2026-08-"+(12+i),score:(4+i)+" : "+(3+i),first:(18.4+i*2.1).toFixed(1)}));}
function openEvidence(metric){
 const name=typeof metric==="string"?metric:metric?.label||metric?.title||"来源回合";
 showDialog(name,"保留当前研究范围，从统计进入回合核验。",
 `<div class="evidence-scope">${esc(state.team)} / ${esc(state.map.toUpperCase())} / ${state.side==="def"?"防守":state.side==="all"?"全部攻防":"进攻"} · 演示样本</div>${roundRows().map(r=>`<div class="evidence-row"><div><b>R${r.round} · vs ${esc(r.opponent)}</b><p>${r.date} · ${r.score} · 首杀 ${r.first}s</p></div><button class="btn small" data-dialog-round="${r.round}" data-dialog-opponent="${esc(r.opponent)}">打开复盘 ↗</button></div>`).join("")}<div class="dialog-footer"><span>返回时恢复研究条件与页面位置</span><button class="text-btn" data-dialog-samples>展开样本页 ↗</button></div>`);
}
function exportSamples(){
 const rows=[["说明","仅为设计演示样本，不是真实比赛分析"],["战队",state.team],["地图",state.map],["分析侧",state.side],["回合","示意对手","首杀秒数"],...roundRows().map(r=>[r.round,r.opponent,r.first])];
 const csv="\ufeff"+rows.map(r=>r.map(v=>'"'+String(v).replace(/"/g,'""')+'"').join(",")).join("\r\n");
 const url=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));const a=document.createElement("a");a.href=url;a.download="FIELDWORK-demo-samples.csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);toast("已导出标注为演示数据的样本 CSV");
}
function openInfo(kind){
 if(kind==="coverage")showDialog("数据与口径","研究结论需要知道数据来自哪里。",
 '<div class="definition"><table><tr><td>来源</td><td>rib.gg VCT / Challengers 2026 二维 replay JSON</td></tr><tr><td>可分析</td><td>二维位置、存活、经济、击杀和技能施放事件、攻防结果</td></tr><tr><td>模型与推断</td><td>胜率曲线、事件同期变化、异常线索、方位分布</td></tr><tr><td>数据缺失</td><td>没有伤害量、爆头率、真实三维高度或完整技能轨迹</td></tr><tr><td>当前覆盖</td><td>本原型未读取实际数据覆盖。正式版应从已发布快照读取数量、日期与缺失赛事。</td></tr></table><p>没有回放不等于没有比赛；缺失、未知和零值需要分别呈现。</p></div>');
 else showDialog("一套连贯的研究动线","主页开始任务，分析页发现问题，回合页核验证据。",
 '<div class="definition"><h3>01 / 研究战队</h3><p>主页选择战队与地图 → 战队研究 → 指标或站位分布 → 来源回合 → 回合复盘 → 返回原研究。</p><h3>02 / 研究选手</h3><p>确定选手样本范围 → 选中选手 → 事件胜率变化与残局校准 → 待复盘回合。</p><h3>03 / 复盘比赛</h3><p>赛事 / 比赛 / 地图 / 回合 → 选择模型与概率视角 → 点击事件观察对应时间。</p><h3>设计范围</h3><p>本次覆盖现有分析能力的界面与动线。完整地图播放器、批注和报告编辑为后续能力。示例中的图表与数值用于设计验证。</p></div><div class="dialog-actions"><a class="btn" href="../WORKBENCH_DESIGN.md" target="_blank">阅读完整设计案 ↗</a><button class="btn primary" data-close>开始体验</button></div>');
}
const api={navigate,update,toast,openEvidence,returnToSource,showDialog,openInfo,exportSamples};
app.addEventListener("click",e=>{
 const b=e.target.closest("button");if(!b)return;
 if(b.dataset.nav){navigate(b.dataset.nav);return;}
 if(b.dataset.shellAction==="normal-state"){update({uiStatus:"normal",...(state.uiStatus==="empty"?{opponent:"",dateFrom:"",dateTo:"",lastN:"10",side:"atk"}:{})});return;}
 if(b.dataset.shellAction)openInfo(b.dataset.shellAction);
});
app.addEventListener("change",e=>{if(e.target.dataset.shellField==="uiStatus")update({uiStatus:e.target.value});});
dialog.addEventListener("click",e=>{
 if(e.target.closest("[data-close]"))dialog.close();
 const r=e.target.closest("[data-dialog-round]");if(r){dialog.close();navigate("replay",{round:Number(r.dataset.dialogRound),cursor:Number(state.time)||0,replayOpponent:r.dataset.dialogOpponent});}
 if(e.target.closest("[data-dialog-samples]")){dialog.close();navigate("team",{section:"samples"});}
 if(e.target===dialog){const rect=dialog.getBoundingClientRect();if(e.clientX<rect.left||e.clientX>rect.right||e.clientY<rect.top||e.clientY>rect.bottom)dialog.close();}
});
dialog.addEventListener("close",()=>{if(dialogOpener?.isConnected)dialogOpener.focus();});
window.addEventListener("popstate",e=>{if(e.state?.fieldwork){state=normalize(e.state.state);source=e.state.source||null;}else{state=readUrl();source=null;}render();window.scrollTo(0,e.state?.scrollY||0);});
if(history.state?.fieldwork){state=normalize(history.state.state);source=history.state.source||null;}else state=readUrl();
shell();writeHistory();render();
})();
