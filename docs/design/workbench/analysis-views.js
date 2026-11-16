(function () {
  'use strict';

  // Presentation fixtures only. No API requests or statistical computation.
  var players = [
    { id: 'north', name: 'north', agent: 'Omen', rounds: 218, wpa: 4.8, excess: 1.4, region: 'CN', tier: 'VCT', stage: '小组赛' },
    { id: 'echo', name: 'echo', agent: 'Sova', rounds: 218, wpa: 3.6, excess: 0.8, region: 'CN', tier: 'VCT', stage: '小组赛' },
    { id: 'vale', name: 'vale', agent: 'Cypher', rounds: 218, wpa: 2.1, excess: 0.3, region: 'CN', tier: 'VCT', stage: '季后赛' },
    { id: 'rook', name: 'rook', agent: 'Raze', rounds: 198, wpa: 1.7, excess: -0.6, region: 'CN', tier: 'VCT', stage: '季后赛' },
    { id: 'moss', name: 'moss', agent: 'Breach', rounds: 198, wpa: -0.4, excess: -0.2, region: 'CN', tier: 'VCT', stage: '小组赛' }
  ];
  var eventRows = [
    { time: 16, type: '击杀', actor: 'north', target: 'Atlas', weapon: 'Phantom', delta: 14.2, p: 71, text: '首个击杀后，模型对进攻方的估计上升。' },
    { time: 31, type: '击杀', actor: 'echo', target: 'Cedar', weapon: 'Vandal', delta: 11.0, p: 87, text: '第二个击杀后到达本回合高位，值得追踪后续如何丢失优势。' },
    { time: 44, type: '下包', actor: 'vale', target: '—', weapon: '—', delta: 3.8, p: 88, text: '进入下包后阶段。安包地点与站位需要结合来源回合核对。' },
    { time: 58, type: '击杀', actor: 'Flint', target: 'north', weapon: 'Vandal', delta: -31.4, p: 51, text: '选手死亡前后的网格差分较大；这是复盘线索，不能直接认定责任。' },
    { time: 76, type: '击杀', actor: 'Flint', target: 'vale', weapon: 'Vandal', delta: -32.0, p: 16, text: '胜率继续回落。连续事件与同期站位变化可能共同影响预测。' },
    { time: 98, type: '拆包', actor: 'Flint', target: '—', weapon: '—', delta: -12.0, p: 0, text: '回合结束：防守方拆包获胜。终点取实际结果，不再是未决胜率预测。' }
  ];
  var curvePoints = [[0,54],[7,55],[15,57],[16,71],[23,74],[30,76],[31,87],[38,84],[43,84.2],[44,88],[49,87],[55,82.4],[57,82.4],[58,51],[64,49],[70,50],[75,48],[76,16],[82,14],[90,12],[97,12],[98,0]];
  function esc(v) { return String(v == null ? '' : v).replace(/[&<>"']/g, function(c) { return ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]; }); }
  function value(s, key, fallback) { return s[key] == null || s[key] === '' ? fallback : s[key]; }
  function sign(n) { return (n > 0 ? '+' : '') + n.toFixed(1); }
  function options(list, selected) { return list.map(function(x) { var item = Array.isArray(x) ? x : [x,x]; return '<option value="'+esc(item[0])+'"'+(String(selected) === String(item[0]) ? ' selected' : '')+'>'+esc(item[1])+'</option>'; }).join(''); }
  function select(label, key, list, selected) { return '<label class="av-field"><span>'+label+'</span><select data-av-field="'+key+'">'+options(list,selected)+'</select></label>'; }
  function pick(s) { return players.find(function(p){ return p.id === s.player; }) || players[0]; }
  function mapName(s) { var m = value(s,'map','Haven'); return m.charAt(0).toUpperCase()+m.slice(1); }
  function demoLine() { return '<span class="av-demo">设计演示 · 选手、样本与数值均为虚构</span>'; }

  function player(s) {
    var selected = pick(s), search = value(s,'playerSearch',''), sort = value(s,'playerSort','wpa');
    var rows = players.filter(function(p) {
      return p.name.toLowerCase().indexOf(search.toLowerCase()) >= 0 &&
        (value(s,'playerRegion','all') === 'all' || s.playerRegion === p.region) &&
        (value(s,'playerTier','VCT') === 'all' || value(s,'playerTier','VCT') === p.tier) &&
        (value(s,'playerStage','all') === 'all' || s.playerStage === p.stage) &&
        (s.playerTeam !== 'other') && p.rounds >= Number(value(s,'playerMin',20));
    }).sort(function(a,b){ return sort === 'clutch' ? b.excess-a.excess : sort === 'rounds' ? b.rounds-a.rounds : b.wpa-a.wpa; });
    if(rows.length && !rows.some(function(p){return p.id===selected.id;})) selected=rows[0];
    var team = value(s,'team','EDward Gaming');
    var review = [
      {round:18, peak:88,wpa:-18.6,opponent:'示意对手 A',date:'08.24',side:'防守'},
      {round:7,peak:82,wpa:-11.3,opponent:'示意对手 B',date:'08.21',side:'进攻'},
      {round:21,peak:76,wpa:2.1,opponent:'示意对手 A',date:'08.24',side:'防守'}
    ];
    return '<section class="player-view">'+
      '<header class="av-title"><div><span class="av-kicker">03 / PLAYER RESEARCH</span><h1>看见表现背后的回合。</h1><p>从样本与事件贡献出发，找到值得与选手一起讨论的片段。</p></div><button class="av-text-button" data-av-action="player-method">指标口径 <span>↗</span></button></header>'+
      '<div class="av-player-scope"><span class="av-scope-title">当前研究</span><strong>'+esc(team)+'</strong><span>全地图 · '+esc(value(s,'playerTier','VCT'))+'</span><span class="av-scope-note">选手统计独立于战队地图 / 攻防筛选</span></div>'+
      '<div class="av-filterline">'+
        '<label class="av-search"><span aria-hidden="true">⌕</span><input type="search" placeholder="搜索选手名称或 ID" value="'+esc(search)+'" data-av-search aria-label="搜索选手"></label>'+
        select('比赛类型','playerTier',[['VCT','仅 VCT'],['VCL','仅 VCL'],['all','全部']],value(s,'playerTier','VCT'))+
        select('赛区','playerRegion',[['all','全部赛区'],['CN','中国'],['Pacific','太平洋'],['EMEA','EMEA'],['Americas','美洲']],value(s,'playerRegion','all'))+
        '<button class="av-outline '+(s.playerFilters ? 'is-active':'')+'" data-av-action="filters" aria-expanded="'+Boolean(s.playerFilters)+'">'+(s.playerFilters ? '收起筛选 −':'更多筛选 +')+'</button></div>'+
      (s.playerFilters ? '<div class="av-advanced">'+
        select('阶段','playerStage',[['all','全部阶段'],['小组赛','小组赛'],['季后赛','季后赛']],value(s,'playerStage','all'))+
        select('战队','playerTeam',[['current',team],['all','全部战队'],['other','其他战队（空样本演示）']],value(s,'playerTeam','current'))+
        '<label class="av-field"><span>起始日期</span><input type="date" value="'+esc(value(s,'playerDateFrom','2026-08-01'))+'" data-av-field="playerDateFrom"></label>'+
        '<label class="av-field"><span>结束日期</span><input type="date" value="'+esc(value(s,'playerDateTo','2026-08-31'))+'" data-av-field="playerDateTo"></label>'+
        select('最少回合','playerMin',[[20,'20 回合'],[200,'200 回合'],[300,'300 回合']],value(s,'playerMin',20))+
        '<button class="av-text-button" data-av-action="reset-player">重置</button></div>' : '')+
      '<div class="av-sampleline"><span>'+rows.length+' 名选手 <i>·</i> 示例库 10 张图 / 218 回合 <i>·</i> '+esc(value(s,'playerDateFrom','2026-08-01'))+' — '+esc(value(s,'playerDateTo','2026-08-31'))+'</span>'+demoLine()+'</div>'+
      '<div class="av-research-layout"><section class="av-roster"><div class="av-section-heading"><h2>选手索引</h2><select class="av-sort" data-av-field="playerSort" aria-label="选手排序">'+options([['wpa','WPA / 回合 ↓'],['clutch','残局超额 ↓'],['rounds','样本回合 ↓']],sort)+'</select></div>'+
        '<table class="av-player-table"><thead><tr><th>选手 / 近期特工</th><th>回合</th><th>WPA / 回合</th></tr></thead><tbody>'+
        (rows.length ? rows.map(function(p,i) { return '<tr class="'+(p.id === selected.id ? 'is-selected':'')+'"><td><button data-av-player="'+p.id+'"><span class="av-row-index">'+String(i+1).padStart(2,'0')+'</span><span><strong>'+p.name+'</strong><small>'+p.agent+' · '+p.stage+'</small></span></button></td><td>'+p.rounds+'</td><td class="'+(p.wpa>=0?'av-positive':'av-negative')+'">'+sign(p.wpa)+' <small>pp</small></td></tr>'; }).join('') : '<tr><td colspan="3"><div class="av-empty"><strong>没有符合条件的示例选手</strong><p>可重置筛选，回到 5 名演示选手。</p><button class="av-outline" data-av-action="reset-player">重置筛选</button></div></td></tr>')+
        '</tbody></table><div class="av-roster-note"><span class="av-note-number">01</span><p>用 WPA 找复盘线索。<br>每回合贡献与样本量一起阅读。</p></div><div class="av-roster-note"><span class="av-note-number">02</span><p>道具窗为 1 秒网格近似，<br>不等于技能的独立因果贡献。</p></div></section>'+
        (rows.length ? '<article class="av-player-detail"><div class="av-player-name"><div><span class="av-kicker">'+esc(team)+' / 示例选手</span><h2>'+selected.name+'<span>'+selected.agent+'</span></h2><p>10 张图 <i>·</i> '+selected.rounds+' 回合 <i>·</i> 特工来自回合记录</p></div><div class="av-main-number"><span>WPA / 回合</span><strong class="'+(selected.wpa>=0?'av-positive':'av-negative')+'">'+sign(selected.wpa)+'<small>pp</small></strong><span>模型差分 · '+selected.rounds+' 回合</span></div></div>'+
          '<section class="av-breakdown"><div class="av-section-heading"><h3>事件贡献拆解</h3><button class="av-text-button" data-av-action="attribution">如何理解？</button></div>'+[
            ['击杀','+24.2 pp','av-pos',86,'158 次 · 高杠杆 34 次 · 低价值 19 次'],
            ['死亡','−21.1 pp','av-neg',75,'136 次 · 与击杀贡献一并观察'],
            ['下包 / 拆包','+1.2 pp','av-pos',13,'下包 +0.9 pp · 拆包 +0.3 pp'],
            ['道具窗','+0.5 pp','av-neutral',8,'近似窗口 · 含站位与并发事件影响']
          ].map(function(b) { return '<div class="av-breakdown-row"><span>'+b[0]+(b[0]==='道具窗'?'<small class="av-inference">近似</small>':'')+'</span><div class="av-bar-track"><i class="'+b[2]+'" style="width:'+b[3]+'%"></i></div><strong>'+b[1]+'</strong><small>'+b[4]+'</small></div>'; }).join('')+'<p class="av-footnote">数值为独立排版样例，不执行真实贡献重算。正式界面应展示总贡献和按回合归一化口径。</p></section>'+
          '<section class="av-review"><div class="av-section-heading"><div><span class="av-kicker">REVIEW QUEUE</span><h3>从领先到失利</h3></div><span class="av-small-note">按队伍峰值胜率排序</span></div><p class="av-section-intro">先确认关键事件与上下文，再讨论选手决策。正 WPA 的输局同样可能值得复盘。</p>'+
          review.map(function(r) { return '<button class="av-review-row" data-av-round="'+r.round+'" data-av-opponent="'+esc(r.opponent)+'"><span class="av-roundmark">R'+r.round+'</span><span class="av-review-match"><strong>'+mapName(s)+' <span>vs '+r.opponent+'</span></strong><small>'+r.date+' · '+r.side+' · 失利</small></span><span class="av-review-metric"><small>队伍峰值</small><strong>'+r.peak+'%</strong></span><span class="av-review-metric"><small>选手 WPA</small><strong class="'+(r.wpa>=0?'av-positive':'av-negative')+'">'+sign(r.wpa)+' pp</strong></span><span class="av-arrow">↗</span></button>'; }).join('')+'</section>'+
          '<section class="av-clutch"><div class="av-section-heading"><h3>残局校准</h3><button class="av-text-button" data-av-action="clutch">计算口径 ↗</button></div><p>赢下 <strong>5 / 18</strong> 个残局 · 模型期望 <strong>3.6 胜</strong> · 超额 <strong class="av-positive">+1.4 胜</strong></p><table><thead><tr><th>情境</th><th>胜 / 样本</th><th>实际胜率</th><th>期望胜率</th><th>超额胜场</th></tr></thead><tbody><tr><td>1 v 1</td><td>3 / 6</td><td>50%</td><td>38%</td><td class="av-positive">+0.72</td></tr><tr><td>1 v 2</td><td>2 / 8</td><td>25%</td><td>14%</td><td class="av-positive">+0.88</td></tr><tr><td>1 v 3+</td><td>0 / 4</td><td>0%</td><td>5%</td><td class="av-negative">−0.20</td></tr></tbody></table><p class="av-footnote">超额胜场 = 实际胜场 − 各残局开始时模型胜率之和；不使用 pp 标记胜场。</p></section>'+
        '</article>' : '<article class="av-no-selection"><span>PLAYER RESEARCH</span><h2>放宽条件，继续研究。</h2><p>空结果保留当前筛选，让下一次调整有据可循。</p></article>')+'</div></section>';
  }

  function probability(t, side) {
    var previous = curvePoints[0], next = curvePoints[curvePoints.length-1];
    for(var i=1;i<curvePoints.length;i++){ if(curvePoints[i][0]>=t){next=curvePoints[i];previous=curvePoints[i-1];break;} }
    var f = Math.max(0,Math.min(1,(t-previous[0])/(next[0]-previous[0]||1)));
    var p = previous[1]+(next[1]-previous[1])*f;
    return side === 'def' ? 100-p : p;
  }
  function nearestEvent(t) { return eventRows.reduce(function(a,b){return Math.abs(b.time-t)<Math.abs(a.time-t)?b:a;}); }
  function eventDetail(e) { return '<span>最近关键事件 · '+e.time+' s</span><h3>'+e.actor+' <span>'+e.type+'</span>'+(e.target!=='—'?' '+e.target:'')+'</h3><p>'+e.text+'</p>'; }
  function eventDelta(e, side) { var delta=side==='def'?-e.delta:e.delta;return '<span>该事件 ΔWP</span><strong class="'+(delta>=0?'is-up':'is-down')+'">'+sign(delta)+' <small>pp</small></strong>'; }
  function curve(s) {
    var side = value(s,'replaySide','atk'), t = Number(value(s,'cursor',58)), x = 42+t/98*708, y = 210-probability(t,side)*1.76;
    var d = curvePoints.map(function(p,i){return (i?'L':'M')+(42+p[0]/98*708).toFixed(1)+' '+(210-(side==='def'?100-p[1]:p[1])*1.76).toFixed(1);}).join(' ');
    return '<svg viewBox="0 0 784 256" class="av-curve" role="img" aria-label="示意胜率曲线，点击可移动时间游标" data-av-action="curve" tabindex="0">'+
      '<defs><linearGradient id="av-curve-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#c39a63" stop-opacity=".18"/><stop offset="100%" stop-color="#c39a63" stop-opacity="0"/></linearGradient></defs>'+
      [0,25,50,75,100].map(function(p){var yy=210-p*1.76;return '<line x1="42" y1="'+yy+'" x2="750" y2="'+yy+'" stroke="'+(p===50?'#4a5048':'#343b34')+'" stroke-dasharray="'+(p===50?'4 5':'0')+'"/><text x="29" y="'+(yy+4)+'" fill="#9ba397" text-anchor="end" font-size="10">'+p+'%</text>';}).join('')+
      eventRows.map(function(e){var xx=42+e.time/98*708;return '<line x1="'+xx+'" y1="34" x2="'+xx+'" y2="210" stroke="#586053" stroke-dasharray="2 6" opacity=".7"/>';}).join('')+
      '<path d="'+d+' L750 210 L42 210 Z" fill="url(#av-curve-fill)"/><path d="'+d+'" fill="none" stroke="#d4ae77" stroke-width="2.5" stroke-linejoin="round"/>'+
      '<line x1="'+x+'" y1="26" x2="'+x+'" y2="216" stroke="#eae9dc" stroke-width="1"/><circle cx="'+x+'" cy="'+y+'" r="5" fill="#eae9dc" stroke="#242b24" stroke-width="3"/>'+
      '<rect x="'+Math.min(684,Math.max(43,x-29))+'" y="4" width="61" height="19" rx="3" fill="#e5e4d7"/><text x="'+Math.min(714,Math.max(73,x+1))+'" y="17" fill="#242b24" text-anchor="middle" font-size="10">'+t.toFixed(1)+' s</text>'+
      [0,20,40,60,80,98].map(function(n){return '<text x="'+(42+n/98*708)+'" y="234" fill="#9ba397" text-anchor="middle" font-size="10">'+n+'s</text>';}).join('')+
      '<circle cx="750" cy="'+(side==='def'?34:210)+'" r="4.5" fill="#d4ae77"/><text x="42" y="253" fill="#8c9589" font-size="9">行动阶段计时 · 已扣除冻结时间</text></svg>';
  }

  function replay(s) {
    var t = Number(value(s,'cursor',58)), side = value(s,'replaySide','atk'), round = Number(value(s,'round',18));
    var nearest = nearestEvent(t);
    var p = probability(t,side), selected = pick(s), activeMap = value(s,'replayMap',mapName(s));
    var activeSeries = s.replaySeries==='demo-b'?'demo-b':'demo-a', opponent = value(s,'replayOpponent',activeSeries==='demo-b'?'示例对手 B':'示例对手 A');
    var matches = [['demo-a','示例对手 A'],['demo-b','示例对手 B']].map(function(item){return [item[0],value(s,'team','EDward Gaming')+' vs '+(item[0]===activeSeries?opponent:item[1])];});
    return '<section class="replay-view">'+
      '<div class="av-replay-breadcrumb"><button data-av-action="return">← 返回'+(s.from==='spatial'?'空间研究':s.from==='team'?'战队研究':s.from==='home'?'工作台':'选手研究')+'</button><span>研究上下文已保留</span>'+demoLine()+'</div>'+
      '<header class="av-title"><div><span class="av-kicker">04 / ROUND REVIEW</span><h1>把一个转折看清楚。</h1><p>胜率、事件与时间游标共享同一处焦点。</p></div><button class="av-text-button" data-av-action="replay-method">模型与数据说明 ↗</button></header>'+
      '<div class="av-replay-filters">'+
        select('级别','replayTier',[['VCT','VCT'],['VCL','VCL'],['all','全部']],value(s,'replayTier','VCT'))+
        select('赛事','replayEvent',[['stage2','2026 · Stage 2'],['stage1','2026 · Stage 1']],value(s,'replayEvent','stage2'))+
        select('比赛','replaySeries',matches,activeSeries)+
        select('地图','replayMap',Array.from(new Set([mapName(s),'Haven','Sunset'])),activeMap)+
        select('模型','replayModel',[['current','当前默认模型'],['baseline','基线模型（布局示意）']],value(s,'replayModel','current'))+'</div>'+
      '<div class="av-round-ribbon"><span>回合</span><div>'+Array.from({length:24},function(_,i){var n=i+1;return '<button data-av-replay-round="'+n+'" class="'+(n===round?'is-active ':'')+'round-def" title="第 '+n+' 回合 · 示例防守获胜" aria-pressed="'+(n===round)+'">'+String(n).padStart(2,'0')+'</button>';}).join('')+'</div><span class="av-round-legend"><b></b> 示例防守胜</span></div>'+
      '<div class="av-console"><div class="av-console-heading"><div><span class="av-console-index">R'+String(round).padStart(2,'0')+'</span><div><h2>'+esc(activeMap)+' <span>/ '+esc(value(s,'team','EDward Gaming'))+' vs '+esc(opponent)+'</span></h2><p>示例情境 · 防守方拆包获胜 <i>·</i> 来源：'+(s.from==='spatial'?'空间研究':s.from==='team'?'战队指标':s.from==='home'?'独立选场':'选手 '+selected.name)+'</p></div></div><div class="av-side-switch" role="group" aria-label="胜率视角"><button data-av-side="atk" class="'+(side==='atk'?'is-active':'')+'">进攻胜率</button><button data-av-side="def" class="'+(side==='def'?'is-active':'')+'">防守胜率</button></div></div>'+
      '<div class="av-review-layout"><div class="av-chart-panel"><div class="av-chart-label"><span>P('+ (side==='atk'?'进攻方':'防守方')+'获胜)</span><span>模型预测曲线 <i></i> 终点为实际结果</span></div>'+curve(s)+
        '<div class="av-transport"><button data-av-action="prev-event" aria-label="上一个关键事件">← 上一事件</button><label><input type="range" min="0" max="98" step="1" value="'+t+'" data-av-cursor aria-label="回合时间游标"><span>'+t.toFixed(0)+' / 98 s</span></label><button data-av-action="next-event" aria-label="下一个关键事件">下一事件 →</button></div><div class="av-interaction-note">交互提案 · 点曲线、拖游标或选择下方事件；三个入口同步定位。切换回合沿用固定示例曲线。</div></div>'+
        '<aside class="av-moment"><span class="av-kicker">CURRENT MOMENT</span><div class="av-moment-time">'+t.toFixed(1)+'<small>s</small></div><div class="av-moment-prob"><span>'+ (side==='atk'?'进攻方':'防守方')+'胜率</span><strong>'+p.toFixed(1)+'<small>%</small></strong></div><div class="av-moment-event">'+eventDetail(nearest)+'</div><div class="av-moment-delta">'+eventDelta(nearest,side)+'</div><p class="av-moment-foot">ΔWP 为前后网格点差分，包含同期变化。终点事件需结合实际胜负解读。</p></aside></div>'+
      '<div class="av-event-heading"><h3>关键事件</h3><span>事件表与游标联动 <i>·</i> 当前 '+(side==='atk'?'进攻':'防守')+'视角</span></div><div class="av-events-scroll"><table class="av-events-table"><thead><tr><th>时间</th><th>事件</th><th>发起者</th><th>目标</th><th>武器</th><th>ΔWP</th><th></th></tr></thead><tbody>'+eventRows.map(function(e){var delta=side==='def'?-e.delta:e.delta;return '<tr class="'+(e===nearest?'is-selected':'')+'"><td><button data-av-time="'+e.time+'">'+e.time.toFixed(1)+' s</button></td><td><span class="av-event-type '+(e.type==='下包'?'is-plant':e.type==='拆包'?'is-defuse':'')+'">'+e.type+'</span></td><td>'+e.actor+'</td><td>'+e.target+'</td><td>'+e.weapon+'</td><td class="'+(delta>=0?'is-up':'is-down')+'">'+sign(delta)+' pp</td><td><button data-av-time="'+e.time+'" aria-label="定位到 '+e.time+' 秒">定位 ↗</button></td></tr>';}).join('')+'</tbody></table></div>'+
      '<div class="av-console-footer"><span>当前模型：'+(s.replayModel==='baseline'?'基线模型（示意）':'默认模型（示意）')+' <i>·</i> 事件只包含击杀、下包、拆包与爆炸</span><button data-av-action="event-method">差分口径 ↗</button></div></div>'+
      '<div class="av-replay-bottom"><span>使用回合证据支持讨论；模型波动不能直接推断选手责任。</span><button class="av-outline" data-av-action="return">返回来源继续研究 →</button></div></section>';
  }

  function bind(root, state, api) {
    root.querySelectorAll('[data-av-field]').forEach(function(el){ el.addEventListener('change',function(){
      var field=el.dataset.avField, patch={};
      if(field==='playerDateFrom'||field==='playerDateTo'){
        var dateFrom=field==='playerDateFrom'?(el.value||'2026-08-01'):value(state,'playerDateFrom','2026-08-01');
        var dateTo=field==='playerDateTo'?(el.value||'2026-08-31'):value(state,'playerDateTo','2026-08-31');
        if(dateFrom&&dateTo&&dateFrom>dateTo){api.toast('起始日期不能晚于结束日期');el.value=value(state,field,field==='playerDateFrom'?'2026-08-01':'2026-08-31');return;}
      }
      patch[field]=el.value;
      if(field==='replaySeries')patch.replayOpponent=el.value==='demo-b'?'示例对手 B':'示例对手 A';
      api.update(patch);if(/Date|replay/.test(field))api.toast('已更新研究上下文；原型使用固定示意样本，不重算真实数据。');
    }); });
    var search=root.querySelector('[data-av-search]');
    if(search) search.addEventListener('input',function(){ var pos=search.selectionStart;api.update({playerSearch:search.value});var active=document.querySelector('[data-av-search]');if(active){active.focus();active.setSelectionRange(pos,pos);} });
    root.querySelectorAll('[data-av-player]').forEach(function(el){el.addEventListener('click',function(){api.update({player:el.dataset.avPlayer});});});
    root.querySelectorAll('[data-av-round]').forEach(function(el){el.addEventListener('click',function(){api.navigate('replay',{round:Number(el.dataset.avRound),player:(root.querySelector('.av-player-table tr.is-selected [data-av-player]')?.dataset.avPlayer || pick(state).id),replayOpponent:el.dataset.avOpponent||'示意对手 A',from:'player',cursor:58});});});
    root.querySelectorAll('[data-av-replay-round]').forEach(function(el){el.addEventListener('click',function(){api.update({round:Number(el.dataset.avReplayRound),cursor:0});});});
    root.querySelectorAll('[data-av-side]').forEach(function(el){el.addEventListener('click',function(){api.update({replaySide:el.dataset.avSide});});});
    root.querySelectorAll('[data-av-time]').forEach(function(el){el.addEventListener('click',function(){api.update({cursor:Number(el.dataset.avTime)});});});
    var range=root.querySelector('[data-av-cursor]');if(range){range.addEventListener('input',function(){
      var t=Number(range.value),side=value(state,'replaySide','atk'),nearest=nearestEvent(t);
      var snapshot=Object.assign({},state,{cursor:t}),svg=root.querySelector('.av-curve');
      if(svg)svg.innerHTML=new DOMParser().parseFromString(curve(snapshot),'image/svg+xml').documentElement.innerHTML;
      root.querySelector('.av-moment-time').innerHTML=t.toFixed(1)+'<small>s</small>';
      root.querySelector('.av-moment-prob strong').innerHTML=probability(t,side).toFixed(1)+'<small>%</small>';
      root.querySelector('.av-moment-event').innerHTML=eventDetail(nearest);
      root.querySelector('.av-moment-delta').innerHTML=eventDelta(nearest,side);
      root.querySelector('.av-events-table tbody').querySelectorAll('tr').forEach(function(row){row.classList.toggle('is-selected',Number(row.querySelector('[data-av-time]').dataset.avTime)===nearest.time);});
      root.querySelector('.av-transport label span').textContent=t+' / 98 s';
    });range.addEventListener('change',function(){api.update({cursor:Number(range.value)});});}
    root.querySelectorAll('[data-av-action]').forEach(function(el){el.addEventListener('click',function(ev){
      var a=el.dataset.avAction;
      if(a==='filters')return api.update({playerFilters:!state.playerFilters});
      if(a==='reset-player')return api.update({playerTier:'VCT',playerRegion:'all',playerStage:'all',playerMin:20,playerSearch:'',playerTeam:'current',playerDateFrom:'2026-08-01',playerDateTo:'2026-08-31'});
      if(a==='return')return api.returnToSource ? api.returnToSource() : api.navigate(value(state,'from','player'));
      if(a==='curve'){var rect=el.getBoundingClientRect();var xx=(ev.clientX-rect.left)/rect.width*784;return api.update({cursor:Math.round(Math.max(0,Math.min(98,(xx-42)/708*98)))});}
      if(a==='prev-event'||a==='next-event'){var t=Number(value(state,'cursor',58)), ts=eventRows.map(function(e){return e.time;}), next=a==='prev-event'?ts.filter(function(n){return n<t;}).pop():ts.find(function(n){return n>t;});return api.update({cursor:next==null?(a==='prev-event'?0:98):next});}
      if(a==='player-method')return api.toast('WPA：事件前后模型胜率差分。无搜索时默认至少 20 回合；应同时展示样本量。它不衡量全部竞技价值。');
      if(a==='attribution')return api.toast('击杀、死亡与安拆包依据事件差分；道具窗是约 1 秒的近似窗口，包含同期站位和事件噪声。不能作为因果归责。');
      if(a==='clutch')return api.toast('超额胜场 = 实际胜场 − 每个 1vX 开始时的模型胜率之和。单位是胜场；实际胜率与期望胜率之差才使用百分点。');
      if(a==='replay-method')return api.toast('已有能力：模型选择、攻防视角、胜率曲线和关键事件。当前页面无 SHAP 或逐帧状态接口；本设计展示游标联动提案，不声称已接入这些能力。');
      if(a==='event-method')return api.toast('ΔWP = 事件后网格点胜率 − 事件前网格点胜率；切换防守视角后符号反转。终点用实际赛果校准。');
    });if(el.dataset.avAction==='curve')el.addEventListener('keydown',function(ev){if(ev.key==='ArrowLeft'||ev.key==='ArrowRight'){ev.preventDefault();api.update({cursor:Math.max(0,Math.min(98,Number(value(state,'cursor',58))+(ev.key==='ArrowLeft'?-1:1)))});}});});
  }
  window.AnalysisViews = {player:player,replay:replay,bind:bind};
})();
