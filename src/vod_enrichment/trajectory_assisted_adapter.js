// Stage 0 glue for the new player-icon annotation template.
// The new template supplies the local magnifier, fixed 18x18 boxes and identity UI;
// this adapter keeps the Stage 0 life/view fields and the frozen import schema in sync.
(() => {
  if (!packet || packet.review_mode !== 'trajectory_reference' ||
      packet.kind !== 'frame' || packet.review_group !== 'assisted') return;
  const HINTS = packet.stage0_hints || {};
  const hintFor = id => HINTS[id] || null;
  const playersFor = () => row().players || [];
  function fillLife(f) {
    let count = 0;
    for (const item of hintFor(row().id)?.life || []) {
      const i = Number(item.slot) - 1, value = item.suggested?.value;
      if (i >= 0 && i < 10 && f.life_states[i] === 'unknown' &&
          ['alive', 'dead'].includes(value) && !['conflict', 'special_phoenix'].includes(item.status)) {
        f.life_states[i] = value;
        count++;
      }
    }
    return count;
  }

  function syncFrame(f) {
    f ??= currentBase();
    f.life_states ??= Array(10).fill('unknown');
    f.view_status ??= 'unknown';
    for (const a of f.annotations || []) {
      if (!Array.isArray(a.box) || a.box.length !== 4) continue;
      a.class_name = 'player_icon';
      const center = [(a.box[0] + a.box[2]) / 2, (a.box[1] + a.box[3]) / 2];
      const previous = a._stage0_box;
      const boxChanged = !!previous && previous.some((value, i) => value !== a.box[i]);
      if (!previous) {
        a._stage0_center_manual = !!a.center_px &&
          Math.hypot(a.center_px[0] - center[0], a.center_px[1] - center[1]) > 0.5;
      }
      if (boxChanged) a._stage0_center_manual = false;
      if (a.center_readable !== false && (!a.center_px || !a._stage0_center_manual)) {
        a.center_readable = true;
        a.center_px = center;
        a.center_method ||= 'rib_projection';
      }
      a._stage0_box = a.box.slice();

      const byId = playersFor().find(p => p.player_id === a.player_id);
      const bySlot = playersFor().find(p => p.slot === a.player_slot);
      if (byId) {
        a.player_slot = byId.slot;
        a.player_name = byId.name;
        a.agent_hint = byId.agent;
        a.team_hint = byId.team;
      } else if (a.player_id === null && a.identity_reviewed === false &&
                 a.identity_prefill_pending === false) {
        a.player_slot = null;
      } else if (bySlot) {
        a.player_id = bySlot.player_id;
        a.player_name = bySlot.name;
        a.agent_hint = bySlot.agent;
        a.team_hint = bySlot.team;
      }
    }
  }

  const currentBase = current;
  current = function () {
    const fresh = !Object.prototype.hasOwnProperty.call(state.frames, row().id) && !row().initial_review;
    const f = currentBase();
    // Older base pages persisted empty drafts before assisted candidates existed.
    // Migrate these once; the marker prevents refilling a later deliberate deletion.
    const legacyEmpty = !fresh && !f.assisted_prefill_initialized &&
      f.status === 'draft' && !f.fully_checked && !f.note?.trim() &&
      f.annotations.length === 0 && (row().annotations || []).length > 0;
    if (legacyEmpty) {
      f.assisted_prefill_recovery_backup = clone(f);
      f.annotations = clone(row().annotations);
      for (const a of f.annotations) {
        const {hint} = iconHintFor(row(), a);
        if (hint && iconSameBox(a.box, hint.original_box)) iconUseHint(a, hint);
        if (!hint || hint.status !== 'adjusted') {
          const {hint: modelHint} = iconModelHintFor(row(), a);
          if (modelHint?.status === 'suggested' && iconSameBox(a.box, modelHint.original_box))
            iconModelApply(a, modelHint, row());
        }
      }
      f.assisted_prefill_recovered = 'legacy_empty_draft_v1';
    }
    f.assisted_prefill_initialized = true;
    syncFrame(f);
    if (fresh) { fillLife(f); f.life_prefill_source = 'hud_rib_candidate'; }
    return f;
  };
  const changedBase = changed;
  changed = function () { syncFrame(currentBase()); return changedBase(); };
  const renderBase = render;
  render = function () { syncFrame(currentBase()); return renderBase(); };
  for (let i = 0; i < 10; i++) {
    const field = $(`life${i}`), base = field.onchange;
    field.onchange = event => { base?.call(field, event); render(); };
  }

  // A manual center edit must win over the box midpoint. Intercept before the
  // base onchange handler calls changed()/render().
  for (const id of ['refX', 'refY']) {
    const el = $(id);
    if (!el) continue;
    const base = el.onchange;
    el.onchange = event => {
      const a = current().annotations[selected];
      if (a) a._stage0_center_manual = true;
      return base?.call(el, event);
    };
  }

  const panel = document.createElement('div');
  panel.className = 'assistPanel';
  panel.innerHTML = '<h3>Stage 0 生命候选与确认</h3>' +
    '<p id="stage0LifeSummary" class="muted"></p>' +
    '<div class="bar">' +
    '<button id="stage0UseLife" type="button">采用建议生命值（仅未知）</button>' +
    '<button id="stage0Confirm" type="button" class="primary">候选正确，确认本张（RIB 预填）</button>' +
    '</div><p class="muted">生命冲突或 Phoenix 特殊状态保留未知；确认前请核对位置、遮挡和身份。</p>';
  const lifeList = $('lifeList');
  if (lifeList) lifeList.parentElement.after(panel); else $('save').before(panel);
  // Reorder the original stable-slot inputs, never reorder life_states itself.
  const lifeDetails = lifeList.parentElement;
  lifeDetails.querySelector('summary').textContent = '生命状态 · 画面左侧 1–5 / 右侧 6–10';
  const lifeLabels = Array.from({length:10},(_,i)=>$(`life${i}`).parentElement);
  const lifeGrid=document.createElement('div');lifeGrid.id='screenLifeGrid';
  const unmapped=document.createElement('div');unmapped.id='unmappedLife';
  lifeList.replaceWith(lifeGrid,unmapped);
  const rightPanel=$('video').closest('section');
  $('video').after(lifeDetails);
  lifeDetails.after(panel);
  function renderScreenLife(){
    const life=hintFor(row().id)?.life||[], counts=new Map();
    for(const h of life)if(Number.isInteger(h.screen_slot)&&h.screen_slot>=1&&h.screen_slot<=10)counts.set(h.screen_slot,(counts.get(h.screen_slot)||0)+1);
    lifeGrid.replaceChildren();unmapped.replaceChildren();
    const used=new Set();
    for(let pos=0;pos<10;pos++){
      const screen=pos%2===0?Math.floor(pos/2)+1:Math.floor(pos/2)+6;
      const h=life.find(h=>h.screen_slot===screen&&counts.get(screen)===1);
      const cell=document.createElement('div');cell.className='screenLifeCell';cell.dataset.screenSlot=screen;
      if(h&&Number.isInteger(h.slot)&&h.slot>=1&&h.slot<=10&&!used.has(h.slot)){
        used.add(h.slot);const label=lifeLabels[h.slot-1];
        label.firstChild.textContent=`${screen<=5?'左':'右'}${screen} · ${h.name} / ${h.agent} `;
        label.title=`保存为稳定选手编号 ${h.slot}`;
        label.querySelector('select').value=current().life_states[h.slot-1];cell.append(label);
      }else cell.textContent=`${screen<=5?'左':'右'}${screen} · 未对应`;
      lifeGrid.append(cell);
    }
    for(let i=0;i<10;i++)if(!used.has(i+1)){
      const p=playersFor().find(p=>p.slot===i+1),label=lifeLabels[i];
      label.firstChild.textContent=`画面位置未对应 · ${p?.name||i+1} / ${p?.agent||''} `;
      label.querySelector('select').value=current().life_states[i];unmapped.append(label);
    }
  }
  // Keep frequent actions visible; collapse provenance rather than requiring
  // scrolling through it between each annotation.
  const dock=document.createElement('div');dock.id='stage0ActionDock';
  for(const id of ['prev','next','pending'])dock.append($(id));
  dock.append($('decision').parentElement,$('complete').parentElement,$('save'));
  document.body.append(dock);
  const info=document.createElement('details');info.id='stage0ExtraInfo';
  info.innerHTML='<summary>说明与候选依据（需要时展开）</summary>';
  document.querySelector('main').before(info);
  for(const id of ['identity','initial','hint'])info.append($(id));
  info.append(cuePanel);
  $('objects').after(iconTools);
  iconTools.after(iconDetailPanel);
  const coords=$('x1').closest('.numbers');
  const advanced=document.createElement('details');advanced.innerHTML='<summary>精确框坐标</summary>';
  coords.before(advanced);advanced.append(coords);
  const style=document.createElement('style');style.textContent=`
    body{padding:12px 16px 100px}header h1{font-size:20px}header p:last-child{display:none}
    #screenLifeGrid{display:grid;grid-template-columns:1fr 1fr;gap:3px 10px}
    .screenLifeCell{min-width:0;font-size:12px}.screenLifeCell label{margin:2px 0;display:flex;align-items:center;justify-content:space-between;gap:4px}
    .screenLifeCell select{padding:3px;flex-shrink:0}#unmappedLife{font-size:12px}#unmappedLife label{display:inline-block;margin:3px 6px 3px 0}
    #stage0ActionDock{position:fixed;bottom:0;left:0;right:0;background:#182534;z-index:20;border-top:1px solid #52667c;display:flex;gap:8px;align-items:center;justify-content:center;flex-wrap:wrap;padding:8px}
    #stage0ActionDock label{margin:0}#stage0ActionDock #save{width:auto}#stage0ActionDock #decision{width:auto}
    #stage0ActionDock button,#stage0ActionDock select{padding:6px}#stage0ActionDock label:has(#complete){font-size:12px}
    .grid>.panel{padding:10px}#video{max-height:240px}.assistPanel h3{display:none}.assistPanel>p:last-child{display:none}
    #stage0LifeSummary{font-size:12px}.assistPanel .bar{margin:5px 0}#iconPreviewInfo{font-size:11px}
    @media(min-width:1000px){.grid>.panel{max-height:calc(100vh - 110px);overflow:auto}.grid{align-items:start}}
    @media(max-width:800px){body{padding-bottom:190px}#stage0ActionDock{gap:4px;font-size:12px}}
  `;document.head.append(style);

  function refreshPanel() {
    renderScreenLife();
    const hint = hintFor(row().id);
    const counts = {agree: 0, conflict: 0, video_only: 0, rib_only: 0, special_phoenix: 0, unknown: 0};
    for (const item of (hint?.life || [])) counts[item.status] = (counts[item.status] || 0) + 1;
    $('stage0LifeSummary').textContent = hint
      ? `生命证据：一致 ${counts.agree || 0} · 冲突 ${counts.conflict || 0} · 仅视频 ${counts.video_only || 0} · 仅 RIB ${counts.rib_only || 0} · 特殊 ${counts.special_phoenix || 0} · 未知 ${counts.unknown || 0}`
      : '本帧没有生命候选。';
    const conflicts = (hint?.life || []).filter(item => ['conflict', 'special_phoenix'].includes(item.status));
    $('stage0Confirm').disabled = !hint || !(hint.rib?.players?.length) || conflicts.length > 0;
    $('stage0Confirm').title = conflicts.length ? '存在冲突或 Phoenix 特殊状态，请先核对生命值'
      : !(hint?.rib?.players?.length) ? '本帧没有 RIB 位置，不能一键确认' : '';
  }

  const renderPanelBase = render;
  render = function () { const value = renderPanelBase(); refreshPanel(); return value; };

  $('stage0UseLife').onclick = () => {
    const hint = hintFor(row().id);
    if (!hint) return message('本帧没有生命候选。');
    checkpoint();
    const count = fillLife(current());
    for (let i = 0; i < 10; i++) $(`life${i}`).value = current().life_states[i];
    changed(); render();
    message(`已采用 ${count} 个建议生命值；冲突和特殊状态保留未知。`);
  };

  $('stage0Confirm').onclick = () => {
    const hint = hintFor(row().id);
    if (!hint) return message('本帧没有候选。');
    const conflicts = (hint.life || []).filter(item => ['conflict', 'special_phoenix'].includes(item.status));
    if (conflicts.length) return message('存在冲突或 Phoenix 特殊状态，请先核对生命值，不能一键确认。');
    if (!(hint.rib?.players?.length)) return message('本帧没有可用 RIB 位置，不能一键确认。');
    if (!current().annotations.length) return message('本帧没有可确认的候选框。');
    if (!$('reviewer').value.trim()) return message('请先填写核验者，再确认本张。');
    fillLife(current());
    current().view_status = 'valid';
    $('viewStatus').value = 'valid';
    $('decision').value = 'confirmed';
    $('complete').checked = true;
    $('save').click();
  };

  const downloadBase = $('download').onclick;
  $('download').onclick = () => {
    const bad = Object.entries(state.frames).filter(([, frame]) =>
      frame.status === 'confirmed' && (frame.annotations || []).some(a => a.occlusion === 'unknown'));
    if (bad.length) {
      const first = packet.images.findIndex(image => image.id === bad[0][0]);
      if (first >= 0) load(first);
      return message(`有 ${bad.length} 张已确认画面存在“遮挡未判断”的框（当前为 ${bad[0][0]}）；请修正并重新保存后再导出。`);
    }
    return downloadBase();
  };

  // The old assisted layer forced the paused AV1 preview onto the source PTS.
  // Keep that behaviour with the new canvas so the magnifier and video agree.
  const video = $('video');
  if (video) video.preload = 'auto';
  function syncVideoToFrame() {
    const video = $('video');
    if (!video) return;
    const target = row().video_ms / 1000;
    const apply = () => {
      try {
        video.pause();
        video.currentTime = target;
        video.addEventListener('seeked', () => {
          try { video.currentTime = Math.min(video.duration || target, target + 0.001); } catch {}
        }, {once: true});
      } catch {}
    };
    if (video.readyState >= 1) apply(); else video.addEventListener('loadedmetadata', apply, {once: true});
  }
  const loadBase = load;
  load = function (i) { const value = loadBase(i); syncVideoToFrame(); return value; };

  const sizeBar = document.createElement('div');
  sizeBar.className = 'bar';
  const sizeInfo = document.createElement('span');
  const normalize = document.createElement('button');
  normalize.textContent = '本张框统一为 18×18（保持中心）';
  sizeBar.append(sizeInfo, normalize);
  $('image').parentElement.parentElement.before(sizeBar);
  function sizeMismatch(a) {
    return Array.isArray(a.box) && (Math.abs(a.box[2]-a.box[0]-18)>0.001 || Math.abs(a.box[3]-a.box[1]-18)>0.001);
  }
  function showSizes() {
    const annotations = current().annotations || [];
    const bad = annotations.filter(sizeMismatch);
    sizeInfo.textContent = `当前标注框：${annotations.length} 个；非 18×18：${bad.length} 个`;
    sizeInfo.title = annotations.map((a,i)=>`${i+1}: ${(a.box[2]-a.box[0]).toFixed(2)}×${(a.box[3]-a.box[1]).toFixed(2)}`).join('；');
    normalize.disabled = !bad.length;
  }
  normalize.onclick = () => {
    const bad = current().annotations.filter(sizeMismatch);
    if (!bad.length) return;
    checkpoint();
    for (const a of bad) {
      const cx=(a.box[0]+a.box[2])/2, cy=(a.box[1]+a.box[3])/2;
      if (cx<9 || cy<9 || cx>row().width-9 || cy>row().height-9) continue;
      a.size_normalization_original_box = a.box.slice();
      a.box=[cx-9,cy-9,cx+9,cy+9];
    }
    changed(); render();
    message('已保持中心统一框尺寸；身份和生命状态保留，可撤销。边缘无法保持中心的框保留原状。');
  };
  const renderWithSizes = render;
  render = function () { const result=renderWithSizes(); showSizes(); return result; };
  showSizes();

  refreshPanel();
})();
