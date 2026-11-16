// Assisted-frame candidate layer. Loaded only on assisted frame pages.
(() => {
  const HINTS = window.TRAJECTORY_ASSISTED_HINTS;
  if (!HINTS || packet.review_group !== 'assisted' || packet.kind !== 'frame') return;
  const FIXED_BOX = Number(HINTS.rib_box_size_px) || 18;

  const hintFor = id => (HINTS.items || {})[id] || null;
  const baseCurrent = current;
  const baseRender = render;
  const baseLoad = load;
  let centerPick = false, centerAdd = false, centerDrag = null;
  let videoSyncToken = 0;

  const style = document.createElement('style');
  style.textContent = `
    .assistPanel{margin:10px 0;padding:12px;border:1px solid #3e566d;border-radius:9px;background:#142231}
    .assistPanel h3{font-size:16px;margin:0 0 8px}
    .assistRow{display:flex;flex-wrap:wrap;gap:7px;align-items:center;margin:7px 0}
    .assistPanel button{padding:6px 9px}.assistPanel button.active{border-color:#f6dc75;color:#f6dc75}
    .assistPanel .muted{font-size:12px}.assistStatus{font-size:13px;color:#b7c6d7;overflow-wrap:anywhere}
    .identityPanel{margin-top:8px;padding-top:8px;border-top:1px solid #304257}
    .identityRow{display:flex;gap:8px;align-items:center;justify-content:space-between;padding:5px 0;border-bottom:1px solid #26384a;font-size:13px}
    .identityRow:last-child{border-bottom:0}.identityRow button{padding:4px 7px;font-size:12px}
    .effectCard{margin:8px 0;padding:6px;border:1px solid #40546b;border-radius:8px;background:#0c121b;max-width:230px}
    .effectCard img{display:block;width:100%;height:auto;border-radius:4px}.effectCard figcaption{font-size:12px;color:#cfe0f1;margin-top:4px}
    .ribThumb{width:54px;height:60px;object-fit:cover;border:1px solid #40546b;border-radius:4px;background:#0c121b}
    .lifeEvidence{display:block;font-size:11px;line-height:1.45;margin-top:2px;color:#a7b8cc}
    .lifeEvidence .agree{color:#7ee5c7}.lifeEvidence .conflict{color:#ff9f9f}.lifeEvidence .single{color:#9bc9ff}
    .lifeEvidence .special{color:#f6dc75}.lifeEvidence .unknown{color:#8d9cac}.lifeEvidence .corrected{color:#d4a5ff}
    .ribMapWrap{position:relative;max-width:480px;margin-top:6px;border:1px solid #40546b;border-radius:6px;overflow:hidden;background:#0c121b}
    .ribMapWrap img{display:block;width:100%;height:auto}.ribMapWrap svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
    .centerHit{cursor:crosshair}.ribMapLabel{font-size:2.1px;fill:#e7eef7;paint-order:stroke;stroke:#101923;stroke-width:.4px}
    #lifeList.assistedLives{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:12px}
    #lifeMatchNote{color:#f6dc75}
    .lifeSide{display:flex;flex-direction:column;gap:8px;min-width:0}.lifeSide strong{color:#cfe0f1;font-size:13px}
    .lifeSide label{min-width:0;overflow-wrap:anywhere}.lifeSide select{width:100%;min-width:0}
    #videoSync[data-state=synced]{color:#7ee5c7}#videoSync[data-state=mismatch]{color:#ff9f9f}#videoSync[data-state=syncing]{color:#f6dc75}#videoSync[data-state=moved]{color:#f6dc75}
  `;
  document.head.append(style);
  document.querySelector('header p:last-child').textContent = '辅助页：RIB 投影框、RIB 1 Hz 位置与 HUD/RIB 生命证据仅作线索；保存即确认，候选不是参考。';

  const panel = document.createElement('div');
  panel.id = 'assistPanel'; panel.className = 'assistPanel';
  panel.innerHTML = `
    <h3>辅助候选：RIB 投影 + 生命互证</h3>
    <p class="muted">候选不是参考，候选数量也不代表准确率。当前只使用 RIB 投影生成固定 18×18 px 的估计框，不应用模型框；粉色圆心=RIB 候选，青色=人工修正。点击头像选中，点“点图设圆心”后点图修正；新增框只需点中心。</p>
    <div class="assistRow">
      <button id="fillCurrent" type="button">补全本张未填写项</button>
      <button id="fillAll" type="button">补全本批未填写项</button>
      <button id="confirmCandidates" type="button" class="primary">候选正确，确认本张</button>
      <button id="nextRibFrame" type="button">跳到下一张有 RIB</button>
      <button id="centerPick" type="button">点图设圆心</button>
      <button id="centerAdd" type="button">补画头像框（点中心）</button>
      <button id="allOcclusionNone" type="button">本张未判断遮挡设为无遮挡</button>
      <label><input id="showRib" type="checkbox" checked> 显示 RIB 位置</label>
      <button id="useLife" type="button">采用建议生命值（仅未知）</button>
    </div>
    <p id="assistStatus" class="assistStatus"></p>
    <div id="identityPanel" class="identityPanel"><p class="muted">先选择一个头像，查看 RIB 身份候选。</p></div>
  `;
  $('objects').after(panel);
  const videoSync = document.createElement('p');
  videoSync.id = 'videoSync'; videoSync.className = 'stamp'; videoSync.dataset.state = 'idle';
  $('videoTime').after(videoSync);
  $('video').addEventListener('timeupdate', () => {
    const status = $('videoSync'), video = $('video');
    if (!status || status.dataset.state === 'syncing') return;
    const target = row().video_ms / 1000, actual = video.currentTime;
    if (Number.isFinite(actual) && Math.abs(actual - target) > 0.05) {
      status.dataset.state = 'moved';
      status.textContent = `视频当前在 ${actual.toFixed(3)} 秒（源帧 ${target.toFixed(3)} 秒）；点击“回到源帧时刻”重新对齐`;
    }
  });
  $('addMode').style.display = 'none';
  for (const id of ['x1', 'y1', 'x2', 'y2']) $(id).closest('label')?.classList.add('hidden');
  const topConfirm = document.createElement('button');
  topConfirm.id = 'confirmCandidatesTop'; topConfirm.type = 'button'; topConfirm.className = 'primary full';
  topConfirm.textContent = '候选正确，确认本张（RIB 预填）';
  $('save').before(topConfirm);

  const mapDetails = document.createElement('details');
  mapDetails.id = 'ribMapDetails'; mapDetails.open = true;
  mapDetails.innerHTML = '<summary>RIB 规范地图提示（约 1 Hz，不参与拟合）</summary><div class="ribMapWrap"><img id="ribOverview" alt="规范地图与 RIB 位置提示"><svg id="ribMapSvg" viewBox="0 0 100 100" preserveAspectRatio="none"></svg></div><p id="ribMapNote" class="muted"></p>';
  $('stage').after(mapDetails);

  const summary = document.createElement('p');
  summary.id = 'lifeEvidenceSummary'; summary.className = 'muted';
  $('lifeList').before(summary);
  const matchNote = document.createElement('p');
  matchNote.id = 'lifeMatchNote'; matchNote.className = 'muted';
  summary.after(matchNote);
  const numbers = $('refX')?.closest('.numbers');
  if (numbers && !numbers.closest('#advancedCoords')) {
    const advanced = document.createElement('details'); advanced.id = 'advancedCoords';
    advanced.innerHTML = '<summary>高级：数字圆心坐标</summary>';
    numbers.parentNode.insertBefore(advanced, numbers); advanced.append(numbers);
  }

  function midpoint(annotation) {
    const box = annotation?.box;
    if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite) || box[2] <= box[0] || box[3] <= box[1]) return null;
    return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2];
  }
  function normalizeBoxes(f) {
    const half = FIXED_BOX / 2;
    for (const annotation of f.annotations || []) {
      if (!Array.isArray(annotation.box) || annotation.box.length !== 4 ||
          !annotation.box.every(Number.isFinite)) continue;
      let center = annotation.center_px;
      if (!Array.isArray(center) || center.length !== 2 || !center.every(Number.isFinite)) {
        center = midpoint(annotation);
      }
      if (!center) continue;
      const cx = Math.max(half, Math.min(row().width - half, center[0]));
      const cy = Math.max(half, Math.min(row().height - half, center[1]));
      annotation.box = [cx-half, cy-half, cx+half, cy+half];
      if (annotation.center_readable && annotation.center_px) annotation.center_px = [cx, cy];
    }
  }
  function sameObject(a, b) {
    const ca = a.center_px || midpoint(a), cb = b.center_px || midpoint(b);
    if (!ca || !cb) return false;
    if (Math.hypot(ca[0] - cb[0], ca[1] - cb[1]) <= 6) return true;
    const ix = Math.max(0, Math.min(a.box[2], b.box[2]) - Math.max(a.box[0], b.box[0]));
    const iy = Math.max(0, Math.min(a.box[3], b.box[3]) - Math.max(a.box[1], b.box[1]));
    const inter = ix * iy, union = (a.box[2]-a.box[0])*(a.box[3]-a.box[1]) + (b.box[2]-b.box[0])*(b.box[3]-b.box[1]) - inter;
    return union > 0 && inter / union >= .25;
  }
  function applyHints(f, hint, mode) {
    if (!hint) return;
    f.annotations ??= [];
    // Old drafts may still carry model-only boxes from the previous UI. They are
    // generated candidates, so remove them when the user explicitly fills/rebuilds
    // the frame; human boxes without candidate_source are preserved.
    f.annotations = f.annotations.filter(annotation =>
      !(annotation.candidate_source === 'model' && !annotation.identity_source));
    f.life_states ??= Array(10).fill('unknown');
    for (const candidate of hint.annotation_candidates || []) {
      const box = candidate.box;
      if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)) continue;
      if (box[2] <= box[0] || box[3] <= box[1]) continue;
      const candidateObject = {box, center_px: candidate.center_px || midpoint({box}), center_readable: true};
      let existing = null;
      if (candidate.identity_source === 'rib') {
        existing = f.annotations.find(annotation => annotation.rib_player_id &&
          annotation.rib_player_id === candidate.rib_player_id);
        if (!existing && candidate.player_slot) {
          existing = f.annotations.find(annotation => !annotation.rib_player_id &&
            annotation.player_slot === candidate.player_slot);
        }
        if (!existing) {
          const geometric = f.annotations.find(annotation => sameObject(annotation, candidateObject));
          if (geometric && (!geometric.player_slot || !candidate.player_slot ||
              geometric.player_slot === candidate.player_slot)) existing = geometric;
        }
      } else {
        existing = f.annotations.find(annotation => sameObject(annotation, candidateObject));
        if (!existing && f.annotations.some(annotation => annotation.identity_source === 'rib' &&
            sameObject(annotation, candidateObject))) continue;
      }
      if (existing) {
        if (existing.candidate_source === 'rib+model' || existing.candidate_source === 'model' ||
            (existing.candidate_source === 'rib' && existing.center_method !== 'manual')) {
          if (existing.center_method !== 'manual') {
            existing.box = [...candidate.box];
            existing.center_px = candidate.center_px;
            existing.center_method = 'rib_projection';
            existing.candidate_source = 'rib';
            existing.box_size_estimated = true;
          }
        }
        if (!existing.center_px && !existing.center_method && existing.center_readable !== false) {
          existing.center_px = candidate.center_px || midpoint(existing);
          existing.center_readable = true;
          existing.center_method = 'model_box_midpoint';
          existing.candidate_source = existing.candidate_source || 'model';
        }
        if (!existing.identity_candidates) existing.identity_candidates = candidate.identity_candidates;
        if (!existing.player_slot && candidate.player_slot) existing.player_slot = candidate.player_slot;
        if (!existing.identity_source && candidate.identity_source) existing.identity_source = candidate.identity_source;
        if (!existing.player_name && candidate.player_name) existing.player_name = candidate.player_name;
        if (!existing.agent_hint && candidate.agent_hint) existing.agent_hint = candidate.agent_hint;
        if (!existing.preview_path && candidate.preview_path) existing.preview_path = candidate.preview_path;
        if (!existing.rib_player_id && candidate.rib_player_id) existing.rib_player_id = candidate.rib_player_id;
        if (existing.rib_snapshot_delta_ms == null && candidate.rib_snapshot_delta_ms != null) existing.rib_snapshot_delta_ms = candidate.rib_snapshot_delta_ms;
        if (existing.rib_time_error_ms == null && candidate.rib_time_error_ms != null) existing.rib_time_error_ms = candidate.rib_time_error_ms;
        if (!existing.preview_sha256 && candidate.preview_sha256) existing.preview_sha256 = candidate.preview_sha256;
        if (!existing.pairing && candidate.pairing) existing.pairing = candidate.pairing;
        continue;
      }
      f.annotations.push({
        box: [...box], class_name: 'player_icon', occlusion: candidate.occlusion || 'none', instance_id: '',
        center_readable: true, center_px: candidate.center_px || midpoint({box}),
        center_method: candidate.center_method || 'model_box_midpoint',
        candidate_source: candidate.candidate_source || 'model',
        candidate_id: candidate.candidate_id, candidate_score: candidate.score,
        agent_hint: candidate.agent_hint, side_hint: candidate.side_hint,
        player_slot: candidate.player_slot || null, identity_source: candidate.identity_source || null,
        player_name: candidate.player_name || null, team_hint: candidate.team_hint || null,
        team_name_hint: candidate.team_name_hint || null, rib_player_id: candidate.rib_player_id || null,
        rib_snapshot_delta_ms: candidate.rib_snapshot_delta_ms || null,
        rib_time_error_ms: candidate.rib_time_error_ms || null, pairing: candidate.pairing || null,
        box_size_estimated: candidate.box_size_estimated || false,
        preview_path: candidate.preview_path || null, preview_sha256: candidate.preview_sha256 || null,
        identity_candidates: candidate.identity_candidates || [],
        hint_image_sha256: row().image_sha256, hint_video_ms: row().video_ms,
      });
    }
    f.annotations = f.annotations.filter(annotation =>
      !(annotation.candidate_source === 'model' && !annotation.identity_source));
    f.life_evidence = hint.life;
    f.hint_applied = true;
    if (!Array.isArray(f.life_screen_slots) || f.life_screen_slots.length !== 10) {
      const mapping = Array(10).fill(null);
      for (const evidence of hint.life || []) {
        if (evidence.screen_slot) mapping[evidence.screen_slot - 1] = evidence.slot;
      }
      f.life_screen_slots = mapping;
    }
    for (let i = 0; i < 10; i++) {
      const evidence = hint.life?.[i];
      if (!evidence) continue;
      const currentValue = f.life_states[i] || 'unknown';
      const suggested = evidence.suggested?.value;
      const fillable = mode === 'auto' || ['agree', 'video_only', 'rib_only', 'human_corrected'].includes(evidence.status);
      if (currentValue === 'unknown' && ['alive', 'dead'].includes(suggested) && fillable) {
        f.life_states[i] = suggested;
      }
    }
  }

  current = function () {
    const r = row(), existed = !!state.frames[r.id];
    const f = baseCurrent();
    const hint = hintFor(r.id);
    if (hint && !existed && f.status === 'draft' && !f.hint_applied) {
      applyHints(f, hint, 'auto');
    }
    return f;
  };

  function emptyDraft(f) {
    return f && f.status === 'draft' && !(f.annotations || []).length &&
      (f.life_states || []).every(value => value === 'unknown') && !String(f.note || '').trim();
  }
  function ensureLifeMapping(f, hint) {
    if (!Array.isArray(f.life_screen_slots) || f.life_screen_slots.length !== 10) {
      f.life_screen_slots = Array(10).fill(null);
    }
    const mapping = f.life_screen_slots;
    const claimed = new Set(mapping.filter(Boolean));
    for (const evidence of hint?.life || []) {
      const screenIndex = evidence.screen_slot ? evidence.screen_slot - 1 : -1;
      if (screenIndex >= 0 && screenIndex < 10 && !mapping[screenIndex] &&
          evidence.slot && !claimed.has(evidence.slot)) {
        mapping[screenIndex] = evidence.slot;
        claimed.add(evidence.slot);
      }
    }
    return mapping;
  }
  function ensureCurrentHint() {
    const r = row(), hint = hintFor(r.id);
    if (!hint) return;
    const existed = !!state.frames[r.id];
    const f = current();
    if (!existed && !f.hint_applied) { applyHints(f, hint, 'auto'); renderLives(); }
    else if (existed && !f.hint_applied && emptyDraft(f)) { applyHints(f, hint, 'auto'); persist(); renderLives(); }
  }

  function dot(svg, x, y, attrs) {
    const circle = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    for (const [key, value] of Object.entries({cx: x, cy: y, ...attrs})) circle.setAttribute(key, value);
    svg.append(circle); return circle;
  }
  function line(svg, x1, y1, x2, y2, attrs) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    for (const [key, value] of Object.entries({x1, y1, x2, y2, ...attrs})) el.setAttribute(key, value);
    svg.append(el); return el;
  }
  function drawRibOnImage() {
    if (!$('showRib').checked) return;
    const hint = hintFor(row().id); const svg = $('canvas');
    for (const cue of hint?.rib?.players || []) {
      if (!cue.position_px) continue;
      const [x, y] = cue.position_px;
      const colour = cue.team === 'A' ? '#6bf0b1' : cue.team === 'B' ? '#ff9f9f' : '#cfd8e3';
      dot(svg, x, y, {r: 3.4, fill: colour, stroke: '#fff', 'stroke-width': .8, opacity: .92, 'pointer-events': 'none'});
      line(svg, x-5, y, x+5, y, {'stroke': colour, 'stroke-width': .7, opacity: .8, 'pointer-events': 'none'});
      line(svg, x, y-5, x, y+5, {'stroke': colour, 'stroke-width': .7, opacity: .8, 'pointer-events': 'none'});
      const label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      label.setAttribute('x', Math.min(x + 5, row().width - 22)); label.setAttribute('y', Math.max(7, y - 5));
      label.setAttribute('class', 'ribMapLabel'); label.textContent = `${cue.name || cue.player_id}${cue.agent ? '·' + cue.agent : ''}`;
      svg.append(label);
    }
  }
  function drawCenters() {
    const svg = $('canvas'), f = current();
    if (!$('showBoxes').checked) return;
    f.annotations.forEach((annotation, index) => {
      const center = annotation.center_px;
      if (!annotation.center_readable || !Array.isArray(center) || center.length !== 2) return;
      const colour = ['model_box_midpoint', 'rib_projection'].includes(annotation.center_method) ? '#ff74dc' : '#63e6ff';
      dot(svg, center[0], center[1], {r: 2.6, fill: colour, stroke: '#fff', 'stroke-width': .7, 'pointer-events': 'none'});
      line(svg, center[0]-4, center[1], center[0]+4, center[1], {'stroke': colour, 'stroke-width': .7, 'pointer-events': 'none'});
      line(svg, center[0], center[1]-4, center[0], center[1]+4, {'stroke': colour, 'stroke-width': .7, 'pointer-events': 'none'});
      dot(svg, center[0], center[1], {r: 7, fill: 'transparent', stroke: 'transparent', 'data-center-index': index, class: 'centerHit'});
    });
  }
  function drawRibMap() {
    const hint = hintFor(row().id);
    const img = $('ribOverview'), svg = $('ribMapSvg'), note = $('ribMapNote');
    if (!hint || !row().overview_url) { $('ribMapDetails').classList.add('hidden'); return; }
    $('ribMapDetails').classList.remove('hidden'); img.src = row().overview_url; svg.replaceChildren();
    const colourFor = cue => cue.team === 'A' ? '#6bf0b1' : cue.team === 'B' ? '#ff9f9f' : '#cfd8e3';
    for (const cue of hint.rib?.players || []) {
      if (!cue.position_plot) continue;
      const [x, y] = cue.position_plot;
      dot(svg, x, y, {r: 1.25, fill: colourFor(cue), stroke: '#fff', 'stroke-width': .25});
      const label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      label.setAttribute('x', Math.min(x + 1.2, 92)); label.setAttribute('y', Math.max(2.4, y - 1.2));
      label.setAttribute('class', 'ribMapLabel'); label.textContent = `${cue.name || cue.player_id}${cue.agent ? '·' + cue.agent : ''}`;
      svg.append(label);
    }
    const audit = HINTS.audit?.maps?.[row().map_id];
    note.textContent = `动作时间 ${hint.action?.window ? Math.round(hint.action.window.action_ms) + ' ms' : '不可用'} · RIB 约 1 Hz，时间误差约 ${Math.round(hint.action?.window?.error_ms || 0)} ms；规范地图点位未参与拟合。` +
      (audit ? ` 盲帧审计中位差 ${audit.distance_px_median?.toFixed(2)} px（仅审计）。` : '');
  }
  function statusClass(status) {
    return status === 'agree' || status === 'human_corrected' ? 'agree' :
      status === 'conflict' ? 'conflict' : status === 'special_phoenix' ? 'special' :
      status === 'video_only' || status === 'rib_only' ? 'single' : 'unknown';
  }
  function lifeText(value) { return value === 'alive' ? '存活' : value === 'dead' ? '死亡' : '未知'; }
  function reasonLabel(reason) {
    const value = String(reason || '');
    if (value.includes('hud_observation_unavailable')) return 'HUD 未读到有效实时行';
    if (value.includes('unmapped_video_time')) return 'RIB 时间未映射';
    if (value.includes('phoenix_special')) return 'Phoenix 特殊状态';
    if (value.includes('insufficient')) return '证据不足';
    return '';
  }
  function previewUrl(path) {
    if (!path) return null;
    if (/^(file:|https?:)/.test(path)) return path;
    return new URL('../../' + path, location.href).href;
  }
  function buildLifeLayout() {
    const list = $('lifeList');
    if (list.dataset.assistedLives) return;
    list.replaceChildren(); list.classList.add('assistedLives');
    for (let side = 0; side < 2; side++) {
      const column = document.createElement('div'); column.className = 'lifeSide';
      const heading = document.createElement('strong');
      heading.textContent = side ? '右侧 · 6–10' : '左侧 · 1–5';
      column.append(heading);
      for (let j = 0; j < 5; j++) {
        const i = side * 5 + j;
        const label = document.createElement('label'); label.id = `lifeLabel${i}`;
        const title = document.createElement('span'); title.id = `lifeTitle${i}`; title.textContent = `画面 ${i+1}`;
        const binding = document.createElement('select'); binding.id = `lifeBind${i}`; binding.className = 'lifeSlotName';
        const select = document.createElement('select'); select.id = `life${i}`;
        for (const [value, text] of [['unknown','未知'],['alive','存活'],['dead','死亡']]) select.append(new Option(text, value));
        const badge = document.createElement('span'); badge.className = 'lifeEvidence';
        label.append(title, binding, select, badge); column.append(label);
        binding.onchange = () => {
          const slot = Number(binding.value) || null; const f = current();
          const previous = f.life_screen_slots[i] || null;
          const other = slot ? f.life_screen_slots.findIndex((value, index) => index !== i && value === slot) : -1;
          if (other >= 0) f.life_screen_slots[other] = previous;
          f.life_screen_slots[i] = slot;
          changed(); renderLives();
          if (other >= 0) {
            message(`已把固定选手 ${slot} 移到画面 ${i + 1}；画面 ${other + 1} 改为${previous ? `固定选手 ${previous}` : '未对应'}。`);
          }
        };
        select.onchange = () => {
          const slot = current().life_screen_slots[i];
          if (!slot) return;
          current().life_states[slot - 1] = select.value; changed(); renderLives();
        };
      }
      list.append(column);
    }
    list.dataset.assistedLives = '1';
  }
  function renderLives() {
    buildLifeLayout();
    const hint = hintFor(row().id), f = current();
    const mapping = ensureLifeMapping(f, hint);
    const roster = hint?.life || Array.from({length: 10}, (_, i) => ({slot: i + 1, name: `选手 ${i + 1}`, agent: ''}));
    for (let i = 0; i < 10; i++) {
      const slot = mapping[i];
      const binding = $(`lifeBind${i}`), select = $(`life${i}`), title = $(`lifeTitle${i}`);
      binding.replaceChildren(new Option('未对应选手', ''));
      for (const entry of roster) binding.append(new Option(`${entry.name || '未知'} · ${entry.agent || '未知'}（固定 ${entry.slot}）`, entry.slot));
      binding.value = slot || '';
      select.disabled = !slot; select.value = slot ? (f.life_states[slot - 1] || 'unknown') : 'unknown';
      select.options[0].textContent = slot ? '未知' : '请先选固定选手';
      binding.title = '先选择固定选手；下面的生命状态下拉框在绑定后启用。';
      select.title = slot ? '该画面位置的生命状态' : '请先在上方选择固定选手';
      title.textContent = `画面 ${i+1} · ${i < 5 ? '左' : '右'}侧第 ${i % 5 + 1} 位`;
      const evidence = hint?.life.find(entry => entry.screen_slot === i + 1) ||
        (slot ? hint?.life.find(entry => entry.slot === slot) : null);
      const badge = $(`lifeLabel${i}`).querySelector('.lifeEvidence');
      badge.replaceChildren();
      if (evidence) {
        const span = document.createElement('span'); span.className = statusClass(evidence.status);
        span.textContent = `视频 ${lifeText(evidence.video?.value)} · RIB ${lifeText(evidence.rib?.value)} · 建议 ${lifeText(evidence.suggested?.value)} · ${evidence.status}${evidence.screen_slot ? '' : ' · 画面未对应'}`;
        badge.title = [evidence.video?.reason, evidence.rib?.reason, evidence.suggested?.reason].filter(Boolean).join(' | ');
        badge.append(span);
      } else if (!slot) {
        badge.textContent = '画面身份未对应；请先在上方选择固定选手，下面的生命状态才会启用。';
      }
    }
    const counts = hint?.life_summary || {};
    summary.textContent = hint ? `本帧生命证据：一致 ${counts.agree||0} · 冲突 ${counts.conflict||0} · 仅视频 ${counts.video_only||0} · 仅 RIB ${counts.rib_only||0} · 特殊 ${counts.special_phoenix||0} · 未知 ${counts.unknown||0}` : '';
    const mappedSlots = new Set(mapping.filter(Boolean));
    const unmatched = (hint?.life || []).filter(entry => !mappedSlots.has(entry.slot));
    const reasons = [...new Set(unmatched.flatMap(entry => [reasonLabel(entry.video?.reason), reasonLabel(entry.rib?.reason)]).filter(Boolean))];
    matchNote.textContent = unmatched.length
      ? `本帧有 ${unmatched.length} 名选手未定位到画面槽位：${unmatched.map(entry => `${entry.name || '未知'} · ${entry.agent || '未知'}（视频${lifeText(entry.video?.value)}，RIB ${lifeText(entry.rib?.value)}）`).join('；')}。${reasons.length ? `原因：${reasons.join('；')}。` : ''}请按实际 HUD 行在上方选择固定选手；无法判断时保留未对应。`
      : '';
  }
  function updateIdentityPanel() {
    const wrap = $('identityPanel'), hint = hintFor(row().id), f = current();
    const annotation = f.annotations[selected];
    wrap.replaceChildren();
    if (!annotation) { const p=document.createElement('p');p.className='muted';p.textContent='先选择一个头像，查看 RIB 身份候选。';wrap.append(p);return; }
    const center = annotation.center_px || midpoint(annotation);
    if (!center) { const p=document.createElement('p');p.className='muted';p.textContent='当前目标没有可判定的圆心；先定位圆心。';wrap.append(p);return; }
    if (annotation.preview_path) {
      const figure = document.createElement('figure'); figure.className = 'effectCard';
      const image = document.createElement('img'); image.src = previewUrl(annotation.preview_path); image.alt = 'RIB 特工头像与地图位置效果图'; image.loading = 'lazy';
      const caption = document.createElement('figcaption');
      caption.textContent = `RIB：${annotation.player_name || '未知选手'} · ${annotation.agent_hint || '未知特工'}${annotation.team_name_hint ? ' · ' + annotation.team_name_hint : ''}`;
      figure.append(image, caption); wrap.append(figure);
    }
    const cues = (hint?.rib?.players || []).map(cue => ({...cue, distance: Math.hypot(center[0]-cue.position_px?.[0], center[1]-cue.position_px?.[1])}))
      .filter(cue => Number.isFinite(cue.distance)).sort((a,b)=>a.distance-b.distance);
    if (!cues.length) { const p=document.createElement('p');p.className='muted';p.textContent='本帧没有可用的 RIB 位置提示；不能据此绑定身份。';wrap.append(p);return; }
    const note = document.createElement('p'); note.className='muted';
    const ambiguous = cues[0].distance <= 24 && cues.length > 1 && Math.abs(cues[1].distance - cues[0].distance) < 4;
    note.textContent = ambiguous ? '多个 24 px 内候选距离接近，保留待选，不自动绑定。' :
      cues[0].distance <= 24 ? '距离只是线索；请结合队伍、特工和遮挡判断。' :
      '没有 24 px 内可采用的 RIB 身份；不要仅凭距离绑定。';
    wrap.append(note);
    for (const cue of cues.slice(0, 6)) {
      const identityRow = document.createElement('div'); identityRow.className='identityRow';
      if (cue.preview_path) {
        const thumb = document.createElement('img'); thumb.className='ribThumb'; thumb.src=previewUrl(cue.preview_path);
        thumb.alt=`${cue.name || cue.player_id} 特工头像和地图位置`; thumb.loading='lazy'; identityRow.append(thumb);
      }
      const label = document.createElement('span');
      label.textContent = `${cue.name || cue.player_id}${cue.agent ? ' · ' + cue.agent : ''}${cue.team_name ? ' · ' + cue.team_name : ''} · 槽位 ${cue.local_slot ?? '未映射'} · ${cue.distance.toFixed(1)} px · Δ${Math.round(cue.snapshot_delta_ms || 0)} ms`;
      const button = document.createElement('button'); button.type='button'; button.textContent='采用身份';
      button.disabled = cue.local_slot == null || cue.distance > 24;
      button.onclick = () => {
        checkpoint(); const target = current().annotations[selected];
        target.player_slot = cue.local_slot; target.identity_source = 'rib_cue';
        target.identity_candidate = {name: cue.name, agent: cue.agent, team: cue.team, team_name: cue.team_name,
          player_id: cue.player_id, snapshot_delta_ms: cue.snapshot_delta_ms, time_error_ms: cue.time_error_ms};
        target.identity_distance_px = cue.distance; target.agent_hint = cue.agent;
        target.hint_image_sha256 = row().image_sha256; target.hint_video_ms = row().video_ms;
        changed(); render(); message('已采用 RIB 身份候选；保存前请核对特工、队伍和遮挡。');
      };
      identityRow.append(label, button); wrap.append(identityRow);
    }
  }
  function updatePanel() {
    const hint = hintFor(row().id); const f = current();
    $('fillCurrent').disabled = !hint; $('fillAll').disabled = !hint;
    $('useLife').disabled = !hint;
    const conflicts = (hint?.life || []).filter(row => ['conflict', 'special_phoenix'].includes(row.status));
    const hasRib = Boolean(hint?.rib?.players?.length);
    $('confirmCandidates').disabled = !hint || !hasRib || conflicts.length > 0;
    $('confirmCandidatesTop').disabled = $('confirmCandidates').disabled;
    const nextRib = packet.images.findIndex((image, i) => i !== index && (hintFor(image.id)?.rib?.players?.length || 0) > 0);
    $('nextRibFrame').disabled = nextRib < 0;
    $('confirmCandidates').title = conflicts.length ? '存在冲突或 Phoenix 特殊状态，请先核对生命值' :
      hasRib ? '候选框、RIB 身份和生命建议核对无误后，一次确认本张' : '本帧没有可用的 RIB 位置，不能一键确认';
    $('centerPick').classList.toggle('active', centerPick); $('centerAdd').classList.toggle('active', centerAdd);
    if (!hint) { $('assistStatus').textContent = '本帧没有候选 sidecar。'; return; }
    const ribCount = hint.rib?.players?.length || 0;
    const annotationCount = hint.annotation_candidates?.length || 0;
    const boxSize = hint.annotation_candidates?.[0]?.box_size_px || HINTS.rib_box_size_px || 18;
    $('assistStatus').textContent = `RIB 标注 ${annotationCount} · 固定框 ${boxSize}×${boxSize} px · RIB 位置 ${ribCount} · 动作时间 ${hint.action?.window ? Math.round(hint.action.window.action_ms) : '不可用'} ms · HUD 邻帧 ${hint.action?.hud_phase || '无'}`;
    const hasVideoLife = (hint.life || []).some(row => ['alive', 'dead'].includes(row.video?.value));
    $('initial').textContent = !hasRib ?
      (hasVideoLife ?
        '本帧没有有效 live RIB 位置，但 Valoscribe/HUD 已预填右侧生命状态；头像框可手动补点或跳到下一张有 RIB。' :
        '本帧没有有效 live RIB（可能是赛后、回放、缺失对齐或布局失效），因此右侧不能预填；请点“跳到下一张有 RIB”。') :
      f.hint_applied ?
        '已加载辅助候选：RIB 投影框、RIB 1 Hz 提示、HUD/RIB 生命互证。候选不是参考；保存即确认。' :
        '本帧已有草稿。点击“补全本张未填写项”只补空项；旧 UI 的模型-only候选会清理，RIB 框会更新为纯投影，人工框/圆心保留。';
    document.querySelectorAll('#objects button').forEach((button, i) => {
      const annotation = f.annotations[i];
      if (!annotation) return;
      if (annotation.player_name || annotation.player_slot) {
        button.textContent = `${annotation.player_name || '头像'} · ${annotation.agent_hint || '?'} · ${annotation.player_slot || '?'}`;
      }
      if (annotation.occlusion === 'unknown') {
        button.textContent += ' · 遮挡未判断';
        button.title = '导入前必须在“所选烟体遮挡”里选择遮挡程度，或点“本张未判断遮挡设为无遮挡”。';
      }
    });
    for (const option of $('refSlot').options) {
      if (!option.value) continue;
      const entry = hint.life?.find(row => row.slot === Number(option.value));
      option.textContent = entry ? `${entry.name || '未知'} · ${entry.agent || '未知'} · 固定 ${entry.slot}` : `本地选手 ${option.value}`;
    }
    renderLives(); updateIdentityPanel(); drawRibMap();
  }

  render = function () {
    normalizeBoxes(current());
    baseRender();
    drawRibOnImage(); drawCenters(); updatePanel();
  };
  load = function (i) {
    baseLoad(i);
    ensureCurrentHint();
    updatePanel();
    syncVideoToFrame();
  };

  // Edge/Chromium can keep presenting the previous compositor frame after a
  // paused seek on the large AV1 source even though the decoder reached the
  // requested PTS. A second sub-frame seek forces the target frame to be
  // presented; the status line makes the synchronization visible.
  function syncVideoToFrame() {
    const video = $('video'), target = row().video_ms / 1000;
    const token = ++videoSyncToken;
    let stage = 0;
    const status = $('videoSync');
    if (!status) return;
    status.dataset.state = 'syncing';
    status.textContent = `视频预览同步中… 目标源帧 ${target.toFixed(3)} 秒`;
    video.preload = 'auto';
    const finish = () => {
      if (token !== videoSyncToken) return;
      video.pause();
      const actual = video.currentTime, drift = actual - target;
      const ok = Number.isFinite(actual) && Math.abs(drift) <= 0.05;
      status.dataset.state = ok ? 'synced' : 'mismatch';
      status.textContent = ok
        ? `视频预览已同步：目标源帧 ${target.toFixed(3)} 秒 · 视频实际 ${actual.toFixed(3)} 秒`
        : `视频预览未对齐：目标源帧 ${target.toFixed(3)} 秒 · 视频实际 ${actual.toFixed(3)} 秒；请点击“回到源帧时刻”重试`;
    };
    const onSeeked = () => {
      if (token !== videoSyncToken) { video.removeEventListener('seeked', onSeeked); return; }
      if (stage === 0) {
        stage = 1;
        video.pause();
        video.currentTime = target + 0.001;
        return;
      }
      video.removeEventListener('seeked', onSeeked);
      finish();
    };
    const start = () => {
      if (token !== videoSyncToken) return;
      video.pause();
      // Force a real seek even when the element already reports the target.
      video.currentTime = Math.abs(video.currentTime - target) < 0.0005
        ? target - 1 / 60
        : target;
    };
    video.addEventListener('seeked', onSeeked);
    if (video.readyState >= 1) start();
    else video.addEventListener('loadedmetadata', start, {once: true});
  }

  const canvas = $('canvas');
  const baseDown = canvas.onpointerdown, baseMove = canvas.onpointermove, baseUp = canvas.onpointerup, baseCancel = canvas.onpointercancel;
  canvas.onpointerdown = event => {
    if (centerAdd) {
      checkpoint(); const p = point(event), size = 18;
      const box = [Math.max(0, p[0]-size/2), Math.max(0, p[1]-size/2), Math.min(row().width, p[0]+size/2), Math.min(row().height, p[1]+size/2)];
      const f = current(); f.annotations.push({box, class_name:'player_icon', occlusion:'none', instance_id:'',
        center_readable:true, center_px:p, center_method:'manual', candidate_source:'human',
        hint_image_sha256:row().image_sha256, hint_video_ms:row().video_ms});
      selected = f.annotations.length - 1; centerAdd = false; changed(); render();
      message('已补入一个头像初始框；继续调整框、圆心和身份。'); return;
    }
    if (centerPick) {
      if (selected < 0) { message('先选择一个头像框，再点图设置圆心。'); return; }
      checkpoint(); const annotation = current().annotations[selected]; annotation.center_px = point(event);
      annotation.center_readable = true; annotation.center_method = 'manual'; annotation.candidate_source = 'human';
      centerPick = false; changed(); render(); return;
    }
    const centerIndex = event.target.getAttribute('data-center-index');
    if (centerIndex !== null) {
      selected = Number(centerIndex); checkpoint(); centerDrag = {index:selected, moved:false};
      canvas.setPointerCapture(event.pointerId); event.preventDefault(); render(); return;
    }
    return baseDown.call(canvas, event);
  };
  canvas.onpointermove = event => {
    if (centerDrag) {
      const annotation = current().annotations[centerDrag.index];
      annotation.center_px = point(event); annotation.center_readable = true;
      annotation.center_method = 'manual'; annotation.candidate_source = 'human';
      centerDrag.moved = true; render(); return;
    }
    return baseMove.call(canvas, event);
  };
  canvas.onpointerup = event => {
    if (centerDrag) {
      const changedCenter = centerDrag.moved; centerDrag = null;
      if (changedCenter) changed(); render(); return;
    }
    return baseUp.call(canvas, event);
  };
  canvas.onpointercancel = event => {
    if (centerDrag) { centerDrag = null; render(); return; }
    return baseCancel.call(canvas, event);
  };

  $('centerPick').onclick = () => { centerPick = !centerPick; centerAdd = false; updatePanel(); };
  $('centerAdd').onclick = () => { centerAdd = !centerAdd; centerPick = false; updatePanel(); };
  $('nextRibFrame').onclick = () => {
    const next = packet.images.findIndex((image, i) => i !== index && (hintFor(image.id)?.rib?.players?.length || 0) > 0);
    if (next >= 0) load(next);
  };
  $('showRib').onchange = render;
  $('fillCurrent').onclick = () => {
    const hint = hintFor(row().id); if (!hint) return; checkpoint(); applyHints(current(), hint, 'fill'); changed(); baseLoad(index); syncVideoToFrame(); message('已补全本张未填写项，未覆盖已有修订。');
  };
  $('fillAll').onclick = () => {
    if (!confirm('补全本批所有未填写项？已有框、圆心、身份和生命值不会被覆盖。')) return;
    const old = index; let count = 0;
    packet.images.forEach((image, i) => {
      const hint = hintFor(image.id); if (!hint) return; index = i;
      const existed = !!state.frames[image.id]; const f = current();
      if (!existed || emptyDraft(f)) { applyHints(f, hint, 'auto'); count++; }
      else { applyHints(f, hint, 'fill'); count++; }
    });
    index = old; persist(); baseLoad(old); syncVideoToFrame(); message(`已补全 ${count} 张的未填写项；请逐张确认。`);
  };
  $('useLife').onclick = () => {
    const hint = hintFor(row().id); if (!hint) return; checkpoint(); const f = current(); let count = 0;
    hint.life.forEach((evidence, i) => {
      if (f.life_states[i] === 'unknown' && ['alive','dead'].includes(evidence.suggested?.value) &&
          !['conflict','special_phoenix'].includes(evidence.status)) { f.life_states[i] = evidence.suggested.value; count++; }
    });
    changed(); baseLoad(index); syncVideoToFrame(); message(`已采用 ${count} 个建议生命值；冲突和特殊状态保留未知。`);
  };
  function confirmCandidates() {
    const hint = hintFor(row().id); if (!hint) return;
    const conflicts = (hint.life || []).filter(row => ['conflict', 'special_phoenix'].includes(row.status));
    if (conflicts.length) return message('存在冲突或 Phoenix 特殊状态，请先核对生命值，不能一键确认。');
    if (!hint.rib?.players?.length) return message('本帧没有可用 RIB 位置，不能一键确认。');
    if (!current().annotations.length) return message('本帧没有可确认的候选框。');
    if (!$('reviewer').value.trim()) return message('请先填写核验者，再确认本张。');
    current().view_status = 'valid';
    $('viewStatus').value = 'valid';
    $('decision').value = 'confirmed';
    $('complete').checked = true;
    $('save').click();
  }
  $('confirmCandidates').onclick = confirmCandidates;
  $('confirmCandidatesTop').onclick = confirmCandidates;
  $('allOcclusionNone').onclick = () => {
    const f = current(), unknown = f.annotations.filter(annotation => annotation.occlusion === 'unknown');
    if (!unknown.length) return message('本张没有未判断遮挡的标注。');
    checkpoint(); unknown.forEach(annotation => { annotation.occlusion = 'none'; });
    changed(); render();
    message(`已把 ${unknown.length} 个未判断遮挡的标注设为无遮挡；请核对后重新确认本张。`);
  };
  const baseSaveClick = $('save').onclick;
  $('save').onclick = () => {
    const status = $('decision').value, f = current();
    if (status !== 'uncertain' && f.annotations.some(annotation => annotation.occlusion === 'unknown')) {
      return message('有标注框的遮挡未判断：请选择遮挡程度，或点“本张未判断遮挡设为无遮挡”。');
    }
    return baseSaveClick();
  };
  const baseDownloadClick = $('download').onclick;
  $('download').onclick = () => {
    const bad = Object.entries(state.frames).filter(([, frame]) =>
      frame.status === 'confirmed' && (frame.annotations || []).some(annotation => annotation.occlusion === 'unknown'));
    if (bad.length) {
      const first = packet.images.findIndex(image => image.id === bad[0][0]);
      if (first >= 0) load(first);
      return message(`有 ${bad.length} 张已确认画面存在“遮挡未判断”的框（当前为 ${bad[0][0]}）；请修正并重新保存后再导出。`);
    }
    return baseDownloadClick();
  };

  const baseAnchorClick = $('anchor').onclick;
  $('anchor').onclick = () => { baseAnchorClick?.(); syncVideoToFrame(); };

  // After the initial load(0), an empty first draft is safe to seed; old non-empty
  // drafts stay untouched until the explicit fill button is used.
  ensureCurrentHint();
  render();
  syncVideoToFrame();
})();
