// Runs inside the existing body-review canvas, only in avatar packets.
const ribOnly=packet.initial_box_source==='rib'||packet.initial_box_source==='rib_snapshot';
const interpolationNote=packet.interpolation_policy
 ?`仅当前后快照间隔≤${packet.interpolation_policy.max_bracket_gap_ms}ms且位移≤${packet.interpolation_policy.max_snapshot_displacement_units}单位时插值；否则只回退到${packet.interpolation_policy.nearest_snapshot_fallback_ms}ms内的真实快照，不外推。`
 :'';
document.title='RIB 引导头像核验';
document.querySelector('h1').textContent='核验头像位置，借助 RIB 确认身份';
document.querySelector('header p:last-child').textContent=ribOnly
 ?`${packet.visual_hints?'新帧中清晰圆环已按视觉建议微调，其余保留 RIB 位置；已有草稿和人工记录保持原位。':'绿色框按 RIB 位置生成，仍需核验。'}${packet.model_assistance?' 单类模型附加建议只预填未开始画面，橙色虚线“可能漏标”需点选。':''}原始候选身份仍待人工确认。${interpolationNote}补漏时点头像圆形主体中心添加 18×18 框；方向箭头和长视野扇形不计入中心。`
 :'绿色框来自视觉检测；蓝色十字来自 RIB 投影，不是标注。补漏时点头像中心即可添加 18×18 框。身份可以留空，请检查整张图。';
document.querySelector('details p').textContent='点每个可见头像的圆形主体中心，使用固定 18×18 像素框；不要把方向箭头或长视野扇形纳入中心，排除死亡标记和技能图标。部分遮挡时仅在圆形主体中心可判定时标注；完全不可见的不画框。RIB 位置和身份是提示，不代表头像一定可见。队伍 A/B 与画面红绿颜色不是同一概念。';
document.querySelectorAll('details p')[1].textContent='选择头像框后，可点击局部放大图定位圆形主体中心，或用方向键微调；新位置使用固定 18×18 框。补漏时先点“点头像中心添加 18×18 框”。视频只提供前后文，标注以左侧固定源帧为准。';
$('addMode').textContent='点头像中心添加 18×18 框';
$('instance').parentElement.classList.add('hidden');
$('decision').options[1].textContent='确认可见头像完整、框已核验';
$('decision').options[2].textContent='确认有小地图，但无可见头像';
document.querySelector('label:has(#complete)').lastChild.textContent=' 已检查整张图，可见头像均已完整标注';
$('note').placeholder='例如：两个头像重叠，身份无法确定；无小地图时选不确定。';
const iconTools=document.createElement('div');
iconTools.innerHTML='<label>选手身份（可选，不影响位置核验）<select id="iconPlayer" class="full"></select></label><p id="iconEvidence" class="stamp"></p><div class="bar"><button id="acceptIdentity">人工确认所选身份</button><button id="clearIdentity">身份留空</button></div><p class="muted">下拉框默认选中 RIB 候选，点击“人工确认所选身份”才会写入身份。“确认本帧”不会确认候选；无需逐框填写，身份留空也可以保存。</p>';
$('objects').after(iconTools);
iconTools.append($('allVisible'));
const cuePanel=document.createElement('div');
cuePanel.innerHTML='<label><input id="showRib" type="checkbox" checked> 显示 RIB 位置候选</label><p id="alignmentInfo" class="stamp"></p><div id="ribRoster" class="objects"></div><div id="prefillConflicts"></div><p class="muted">蓝色十字可能是前后 RIB 快照插值位置。点击名单高亮位置。补漏时点“点头像中心添加 18×18 框”，再点头像中心；提示点本身不会导出为训练框。</p>';
$('hint').after(cuePanel);
const iconDetailPanel=document.createElement('div');
iconDetailPanel.innerHTML='<h2>所选头像 · 原生像素放大</h2><p class="muted">点击放大图定位中心，生成固定 18×18 框。方向键每次移动 1px，Shift + 方向键移动 5px；输入文字或选择选项时不抢键。黄框 / 十字为当前框 / 中心，蓝色虚线 / 十字为原框 / 中心。所有位置修改均可撤销。</p><canvas id="iconPreview" tabindex="0" aria-label="所选头像的原生像素放大图，点击定位中心" style="display:block;max-width:100%;height:auto;image-rendering:pixelated;touch-action:none;cursor:crosshair"></canvas><p id="iconPreviewInfo" class="stamp"></p><p id="iconRefinementInfo" class="stamp"></p><div class="bar"><button id="applyIconRefinement">采用此框视觉建议</button><button id="revertIconRefinement">撤回视觉修正到原框</button></div><details id="iconRefinementDetails" class="hidden"><summary>视觉建议依据与原始元数据</summary><pre id="iconRefinementEvidence" style="white-space:pre-wrap;overflow-wrap:anywhere"></pre></details>';
$('objects').before(iconDetailPanel);
const modelAssistPanel=document.createElement('div');
modelAssistPanel.id='modelAssistPanel';
modelAssistPanel.innerHTML='<h2>单类模型附加建议 · 待核验</h2><p id="modelAssistInfo" class="stamp"></p><div id="modelMissing" class="objects"></div><div class="bar"><button id="applyModelHint">采用模型微调</button><button id="revertModelHint">撤回模型建议</button></div><details id="modelAssistDetails" class="hidden"><summary>模型建议依据与摘要</summary><pre id="modelAssistEvidence" style="white-space:pre-wrap;overflow-wrap:anywhere"></pre></details>';
modelAssistPanel.classList.toggle('hidden',!packet.model_assistance);
$('objects').before(modelAssistPanel);
const iconTimeLabel=document.createElement('p');iconTimeLabel.id='iconActiveTime';iconTimeLabel.className='stamp';
$('progress').after(iconTimeLabel);
const ICON_IDLE_MS=60000,iconTimeTotals=new Map();
let iconTimeState=state,iconTimeFrame=null,iconLastTick=performance.now(),iconLastActivity=iconLastTick;
let iconTimeRunning=!document.hidden&&document.hasFocus(),iconPreviewCrop=null;
function iconSameBox(a,b){return Array.isArray(a)&&Array.isArray(b)&&a.length===4&&b.length===4&&a.every((v,i)=>v===b[i])}
function iconValidBox(box,r){return Array.isArray(box)&&box.length===4&&box.every(Number.isFinite)&&box[0]>=0&&box[1]>=0&&box[2]<=r.width&&box[3]<=r.height&&box[2]>box[0]&&box[3]>box[1]}
function iconNewId(r,kind='manual'){
 const random=globalThis.crypto.randomUUID?.()||Array.from(globalThis.crypto.getRandomValues(new Uint32Array(4)),v=>v.toString(16).padStart(8,'0')).join('');
 return kind==='manual'?`manual:${random}`:`${kind}:${r.id}:${random}`;
}
function iconSyncTimeState(){
 // A JSON restore replaces state; undo replaces only a frame and must not rewind its timer.
 if(iconTimeState===state)return;
 iconTimeState=state;iconTimeTotals.clear();iconTimeFrame=null;iconLastTick=performance.now();
}
function iconWriteTime(f,id){
 iconSyncTimeState();
 if(!iconTimeTotals.has(id)){
  const activeDuration=f.review_duration_method==='active_visible_v1'?f.review_duration_ms:undefined;
  if(f.active_review_time_version!==1&&activeDuration===undefined&&Number.isFinite(f.review_duration_ms)&&f.legacy_review_duration_ms===undefined)f.legacy_review_duration_ms=f.review_duration_ms;
  const prior=f.active_review_ms??activeDuration;
  iconTimeTotals.set(id,Number.isFinite(prior)&&prior>=0?prior:0);
 }
 f.active_review_time_version=1;f.active_review_idle_ms=ICON_IDLE_MS;
 f.active_review_ms=Math.floor(iconTimeTotals.get(id));f.review_duration_ms=f.active_review_ms;f.review_duration_method='active_visible_v1';
}
function iconEnsureAnnotations(f,r){
 const used=new Set(f.annotations.map(a=>a.annotation_id).filter(Boolean));
 for(const a of f.annotations){
  if(a.rib_player_id!==undefined&&a.rib_player_id!==null&&String(a.rib_player_id)!==''){
   const id=`rib:${r.id}:${a.rib_player_id}`;
   if(a.annotation_id&&a.annotation_id!==id&&a.legacy_annotation_id===undefined)a.legacy_annotation_id=a.annotation_id;
   a.annotation_id=id;
  }else if(!a.annotation_id){
   const sourceIndex=(r.annotations||[]).findIndex((source,i)=>iconSameBox(source.box,a.box)&&!used.has(source.annotation_id||`source:${r.id}:${i}`));
   a.annotation_id=sourceIndex<0?iconNewId(r,'legacy'):(r.annotations[sourceIndex].annotation_id||`source:${r.id}:${sourceIndex}`);
  }
  used.add(a.annotation_id);
  if(!a.review_original_box)a.review_original_box=clone(a.visual_refinement?.original_box||a.original_box||a.box);
 }
 iconWriteTime(f,r.id);
}
function iconHintFor(r,a){
 const frame=packet.visual_hints?.rows?.[r.id];
 if(!frame)return {hint:null,error:''};
 if(!packet.visual_hints.version||!r.image_sha256||frame.image_sha256!==r.image_sha256)return {hint:null,error:'视觉建议的版本或源图哈希不匹配，未应用。'};
 if(!Array.isArray(frame.annotations))return {hint:null,error:'视觉建议列表无效，未应用。'};
 const matches=frame.annotations.filter(h=>h&&h.annotation_id===a.annotation_id);
 if(!matches.length)return {hint:null,error:''};
 if(matches.length!==1||state.frames[r.id]?.annotations.filter(item=>item.annotation_id===a.annotation_id).length!==1)return {hint:null,error:'此框视觉建议 ID 重复，未应用。'};
 const hint=matches[0];
 if(!iconValidBox(hint.original_box,r)||!iconValidBox(hint.box,r)||!['adjusted','unchanged'].includes(hint.status)||
    (hint.status==='unchanged'&&!iconSameBox(hint.box,hint.original_box)))return {hint:null,error:'视觉建议的坐标或状态无效，未应用。'};
 return {hint,error:''};
}
function iconUseHint(a,hint){
 a.box=clone(hint.box);a.visual_refinement={...clone(hint),applied:hint.status==='adjusted',...(packet.visual_hints?.sha256?{source_sha256:packet.visual_hints.sha256}:{})};
 if(packet.review_mode==='trajectory_reference'&&a.center_readable!==false){a.center_px=[(a.box[0]+a.box[2])/2,(a.box[1]+a.box[3])/2];a.center_method='visual_ring_candidate';}
 delete a.visual_refinement_reverted;
}
function iconModelFrame(r){
 if(!packet.model_assistance)return {frame:null,error:''};
 if(packet.model_assistance.version!=='player-icon-model-assistance-1'||!r.image_sha256)
  return {frame:null,error:'模型建议版本或源图指纹无效，未应用。'};
 const frame=packet.model_assistance.rows?.[r.id];
 if(!frame)return {frame:null,error:''};
 if(frame.image_sha256!==r.image_sha256||!Array.isArray(frame.annotations)||!Array.isArray(frame.missing))
  return {frame:null,error:'模型建议与当前源图不匹配，未应用。'};
 return {frame,error:''};
}
function iconModelHintFor(r,a){
 const {frame,error}=iconModelFrame(r);
 if(!frame||!a)return {hint:null,error};
 const matches=frame.annotations.filter(h=>h&&h.annotation_id===a.annotation_id);
 if(!matches.length)return {hint:null,error:''};
 if(matches.length!==1||current().annotations.filter(item=>item.annotation_id===a.annotation_id).length!==1)
  return {hint:null,error:'模型建议 ID 重复，未应用。'};
 const hint=matches[0];
 if(!iconValidBox(hint.original_box,r)||!iconValidBox(hint.model_box,r)||
    !['suggested','conflict'].includes(hint.status)||!Number.isFinite(hint.confidence))
  return {hint:null,error:'模型建议坐标或状态无效，未应用。'};
 return {hint,error:''};
}
function iconMissingFor(r,candidateId){
 const {frame}=iconModelFrame(r);
 return frame?.missing?.find(c=>c.candidate_id===candidateId)||null;
}
function iconModelApply(a,hint,r){
 const prior=a.model_suggestion;
 a.box=clone(hint.model_box);
 if(packet.review_mode==='trajectory_reference'&&a.center_readable!==false){a.center_px=[(a.box[0]+a.box[2])/2,(a.box[1]+a.box[3])/2];a.center_method='model_center_candidate';}
 a.model_suggestion={applied:true,status:'adopted',annotation_id:a.annotation_id,
  model_sha256:packet.model_assistance.model_sha256||null,
  image_sha256:r.image_sha256,original_box:clone(hint.original_box),suggested_box:clone(hint.model_box),
  confidence:hint.confidence,center_distance_px:hint.center_distance_px,
  ring_priority:!!hint.ring_priority,source_sha256:packet.model_assistance.sha256||null,
  reverted_from:prior?.reverted_from||null};
 delete a.model_suggestion_reverted;
}
function iconMissingAdopt(r,candidate){
 let existing=current().annotations.findIndex(a=>a.model_suggestion?.candidate_id===candidate.candidate_id);
 if(existing>=0){selected=existing;render();return}
 checkpoint();
 const annotation={annotation_id:`model:${candidate.candidate_id}`,box:clone(candidate.box),class_name:'player_icon',
  occlusion:'unknown',instance_id:'',player_id:null,agent:null,team:null,identity_reviewed:false,
  proposal_method:'model_possible_missed_candidate',
  model_suggestion:{applied:true,status:'adopted',candidate_id:candidate.candidate_id,annotation_id:null,
   model_sha256:packet.model_assistance.model_sha256||null,image_sha256:r.image_sha256,original_box:null,
   suggested_box:clone(candidate.box),confidence:candidate.confidence,center_distance_px:null,
   missing_candidate:true,source_sha256:packet.model_assistance.sha256||null}};
 current().annotations.push(annotation);selected=current().annotations.length-1;
 changed();render();message('已点击“可能漏标”候选并生成待核验 18×18 框；请判断遮挡，必要时移动或删除。');
}
function iconFlushTime(now=performance.now()){
 iconSyncTimeState();
 const f=state.frames[iconTimeFrame];
 if(f){
  iconWriteTime(f,iconTimeFrame);
  if(iconTimeRunning)iconTimeTotals.set(iconTimeFrame,iconTimeTotals.get(iconTimeFrame)+Math.max(0,Math.min(now,iconLastActivity+ICON_IDLE_MS)-iconLastTick));
  iconWriteTime(f,iconTimeFrame);
 }
 iconLastTick=now;
 const elapsed=state.frames[row().id]?.active_review_ms||0;
 iconTimeLabel.textContent=`本帧有效核验时间 ${Math.floor(elapsed/60000)}分${Math.floor(elapsed/1000)%60}秒 · 切到后台、窗口失焦或闲置超过 60 秒暂停；旧版总停留时间不计入。`;
}
const iconPersistBase=persist;
persist=function(){
 iconFlushTime();
 for(const [id,f] of Object.entries(state.frames))iconEnsureAnnotations(f,rows.get(id));
 iconPersistBase();
};
let highlightedPlayer=null;
const iconCurrentBase=current;
current=function(){
 const r=row();
 const fresh=!Object.prototype.hasOwnProperty.call(state.frames,r.id)&&!r.initial_review;
 if(!state.frames[r.id]&&r.initial_review)state.frames[r.id]=clone(r.initial_review);
 const f=iconCurrentBase();
 iconEnsureAnnotations(f,r);
 // Display-only sidecars never replace a saved draft or an initial human review.
 if(fresh)for(const a of f.annotations){
  const {hint}=iconHintFor(r,a);
  if(hint&&iconSameBox(a.box,hint.original_box))iconUseHint(a,hint);
  const ringAdjusted=!!(hint&&hint.status==='adjusted');
  if(!ringAdjusted){
   const {hint:modelHint}=iconModelHintFor(r,a);
   if(modelHint&&modelHint.status==='suggested'&&iconSameBox(a.box,modelHint.original_box))iconModelApply(a,modelHint,r);
  }
 }
 if(!f.review_started_at)f.review_started_at=new Date().toISOString();
 if(!Array.isArray(f.resolved_prefill_conflicts))f.resolved_prefill_conflicts=[];
 for(const a of f.annotations){
  a.class_name='player_icon';
  if(a.player_id===undefined)a.player_id=null;
  if(a.agent===undefined)a.agent=null;
  if(a.team===undefined)a.team=null;
  if(a.identity_reviewed===undefined)a.identity_reviewed=false;
 }
 return f;
};
function iconFixedBox(cx,cy,r=row()){
 if(r.width<18||r.height<18)return null;
 const x=Math.max(0,Math.min(r.width-18,cx-9)),y=Math.max(0,Math.min(r.height-18,cy-9));
 return [x,y,x+18,y+18];
}
function iconMoveCenter(cx,cy){
 const a=current().annotations[selected],box=iconFixedBox(cx,cy);
 if(!a||drag)return;
 if(!box)return message('源图小于 18×18 像素，无法生成固定尺寸框。');
 if(iconSameBox(a.box,box))return;
 checkpoint();a.box=box;changed();render();
}
function iconRenderPreview(){
 const r=row(),a=current().annotations[selected],canvas=$('iconPreview'),source=$('image'),ctx=canvas.getContext('2d');
 iconPreviewCrop=null;ctx.clearRect(0,0,canvas.width,canvas.height);
 canvas.classList.toggle('hidden',!a);
 if(!a){$('iconPreviewInfo').textContent='先选中一个头像框，再点击局部放大图微调中心。';return}
 if(!source.complete||!source.naturalWidth||source.src!==new URL(r.image_url,document.baseURI).href){$('iconPreviewInfo').textContent='等待当前源图加载，暂不可定位。';return}
 if(source.naturalWidth!==r.width||source.naturalHeight!==r.height){$('iconPreviewInfo').textContent='源图尺寸与标注尺寸不一致，已禁用预览定位。';return}
 const cx=(a.box[0]+a.box[2])/2,cy=(a.box[1]+a.box[3])/2,w=Math.min(48,r.width),h=Math.min(48,r.height),scale=6;
 const x=Math.max(0,Math.min(r.width-w,Math.floor(cx-w/2))),y=Math.max(0,Math.min(r.height-h,Math.floor(cy-h/2)));
 canvas.width=w*scale;canvas.height=h*scale;ctx.imageSmoothingEnabled=false;
 ctx.drawImage(source,x,y,w,h,0,0,canvas.width,canvas.height);
 function overlay(box,color,dashed){
  if(!iconValidBox(box,r))return;
  ctx.strokeStyle=color;ctx.lineWidth=1.5;ctx.setLineDash(dashed?[5,4]:[]);
  ctx.strokeRect((box[0]-x)*scale,(box[1]-y)*scale,(box[2]-box[0])*scale,(box[3]-box[1])*scale);
  const px=((box[0]+box[2])/2-x)*scale,py=((box[1]+box[3])/2-y)*scale;
  ctx.setLineDash([]);ctx.beginPath();ctx.moveTo(px-6,py);ctx.lineTo(px+6,py);ctx.moveTo(px,py-6);ctx.lineTo(px,py+6);ctx.stroke();
 }
 const original=a.visual_refinement?.original_box||a.review_original_box;
 overlay(original,'#7db9ff',true);overlay(a.box,'#ffe179',false);
 iconPreviewCrop={frame:r.id,annotation:a.annotation_id,x,y,w,h};
 $('iconPreviewInfo').textContent=`源图像素 6×（不平滑） · 中心 (${cx.toFixed(1)}, ${cy.toFixed(1)}) · 当前框 ${a.box.map(v=>v.toFixed(1)).join(', ')} · 原框 ${original?.join(', ')||'未知'}`;
}
function iconRenderRefinement(){
 const a=current().annotations[selected],apply=$('applyIconRefinement'),revert=$('revertIconRefinement');
 apply.disabled=true;revert.disabled=true;$('iconRefinementDetails').classList.add('hidden');
 if(!a){$('iconRefinementInfo').textContent='';return}
 const {hint,error}=iconHintFor(row(),a),applied=a.visual_refinement,meta=hint||applied;
 if(!meta){$('iconRefinementInfo').textContent=error||'此框没有视觉修正建议。';return}
 const original=applied?.original_box;
 apply.disabled=!hint||hint.status!=='adjusted'||!iconSameBox(a.box,hint.original_box)||iconSameBox(hint.box,hint.original_box);
 revert.disabled=!iconValidBox(original,row())||iconSameBox(a.box,original);
 const appliedHere=applied&&applied.applied!==false&&iconSameBox(a.box,applied.box)&&applied.status==='adjusted';
 const status=a.visual_refinement_reverted?'已撤回视觉修正；当前位置仍需核验'
  :appliedHere?'已视觉修正，仍待人工核验':applied?.applied?'已采用视觉建议，随后手动调整；仍待核验':meta.status==='unchanged'?'保留原位，仍待核验':'视觉建议待采用 / 待核验';
 const reason=typeof meta.reason==='string'?meta.reason:JSON.stringify(meta.reason??meta.reasons??'未提供原因');
 const alreadyApplied=hint&&applied?.applied&&iconSameBox(a.box,hint.box);
 $('iconRefinementInfo').textContent=`${status}。原因：${reason}。${error}${hint&&!alreadyApplied&&!iconSameBox(a.box,hint.original_box)?' 当前框已有修改，已禁用采用建议以保留手动位置。':''}`;
 $('iconRefinementDetails').classList.remove('hidden');
 $('iconRefinementEvidence').textContent=JSON.stringify({suggestion:hint,visual_refinement:applied||null},null,2);
}
$('applyIconRefinement').onclick=()=>{
 const a=current().annotations[selected];if(!a||drag)return;
 const {hint,error}=iconHintFor(row(),a);
 if(!hint||hint.status!=='adjusted'||!iconSameBox(a.box,hint.original_box))return message(error||'当前框已修改或没有有效建议，未应用。');
 checkpoint();iconUseHint(a,hint);changed();render();message('已采用视觉建议，身份、遮挡等字段保留；请人工核验，可撤回或撤销。');
};
$('revertIconRefinement').onclick=()=>{
 const a=current().annotations[selected],original=a?.visual_refinement?.original_box;
 if(!a||drag||!iconValidBox(original,row())||iconSameBox(a.box,original))return;
 checkpoint();a.visual_refinement_reverted={at:new Date().toISOString(),from_box:clone(a.box)};
 a.box=clone(original);a.visual_refinement.applied=false;changed();render();message('已撤回原框，保留身份、遮挡和视觉建议依据；本次撤回也可撤销。');
};
$('applyModelHint').onclick=()=>{
 const r=row(),a=current().annotations[selected];if(!a||drag)return;
 const {hint,error}=iconModelHintFor(r,a),ring=iconHintFor(r,a).hint;
 if(!hint||hint.status!=='suggested'||!iconSameBox(a.box,hint.original_box))return message(error||'当前框已修改、圆环优先或没有有效模型建议，未应用。');
 if(ring?.status==='adjusted'&&(a.visual_refinement?.applied||iconSameBox(a.box,ring.box)))return message('已有圆环微调建议优先；请先逐框撤回圆环建议再采用模型建议。');
 checkpoint();iconModelApply(a,hint,r);changed();render();message('已采用模型微调，保存了模型摘要、源图摘要、原框和建议框；请人工核验，可撤回或撤销。');
};
$('revertModelHint').onclick=()=>{
 const r=row(),a=current().annotations[selected],suggestion=a?.model_suggestion;
 if(!a||drag||!suggestion)return;
 if(suggestion.missing_candidate){
  if(!iconSameBox(a.box,suggestion.suggested_box)||a.player_id!==null||a.identity_reviewed)
   return message('此漏标候选已有人工位置或身份，请用“删除所选框”逐框移除。');
  checkpoint();current().annotations.splice(selected,1);selected=-1;changed();render();
  message('已撤回模型漏标候选，未改动其他人工框。');return;
 }
 const original=suggestion.original_box;if(!iconValidBox(original,r)||iconSameBox(a.box,original))return;
 checkpoint();a.model_suggestion_reverted={at:new Date().toISOString(),from_box:clone(a.box)};
 a.box=clone(original);a.model_suggestion={...suggestion,applied:false,status:'reverted'};changed();render();
 message('已撤回模型微调并恢复原 RIB 框；身份、遮挡和人工字段保持不变，本次撤回也可撤销。');
};
$('iconPreview').onpointerdown=event=>{
 if(event.button!==0||!iconPreviewCrop)return;
 const a=current().annotations[selected],crop=iconPreviewCrop;
 if(!a||crop.frame!==row().id||crop.annotation!==a.annotation_id||!$('showBoxes').checked)return;
 const bounds=$('iconPreview').getBoundingClientRect();if(!bounds.width||!bounds.height)return;
 event.preventDefault();$('iconPreview').focus({preventScroll:true});
 iconMoveCenter(crop.x+(event.clientX-bounds.left)/bounds.width*crop.w,crop.y+(event.clientY-bounds.top)/bounds.height*crop.h);
};
$('image').addEventListener('load',iconRenderPreview);
$('image').addEventListener('error',()=>{iconPreviewCrop=null;$('iconPreviewInfo').textContent='源图加载失败，无法使用局部预览。'});
document.addEventListener('keydown',event=>{
 const directions={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]},direction=directions[event.key];
 if(!direction||event.defaultPrevented||event.isComposing||event.altKey||event.ctrlKey||event.metaKey||drag||!$('showBoxes').checked)return;
 if(event.target?.closest?.('input,textarea,select,[contenteditable]:not([contenteditable="false"]),[role="textbox"],video,audio'))return;
 const a=current().annotations[selected];if(!a)return;
 event.preventDefault();const step=event.shiftKey?5:1;
 iconMoveCenter((a.box[0]+a.box[2])/2+direction[0]*step,(a.box[1]+a.box[3])/2+direction[1]*step);
});
function iconSvgModelBox(svg,box,color,dashed,candidateId=null){
 const ns='http://www.w3.org/2000/svg',rect=document.createElementNS(ns,'rect');
 rect.setAttribute('x',box[0]);rect.setAttribute('y',box[1]);rect.setAttribute('width',box[2]-box[0]);rect.setAttribute('height',box[3]-box[1]);
 rect.setAttribute('fill',candidateId?'rgba(0,0,0,0.01)':'transparent');rect.setAttribute('stroke',color);
 rect.setAttribute('stroke-width',candidateId?'1.5':'1.3');rect.setAttribute('stroke-dasharray',dashed?'4 3':'');
 rect.style.pointerEvents=candidateId?'all':'none';
 if(candidateId)rect.setAttribute('data-model-candidate',candidateId);
 svg.append(rect);return rect;
}
function iconRenderModelOverlay(r){
 if(!packet.model_assistance||!$('showBoxes').checked)return;
 const {frame}=iconModelFrame(r);if(!frame)return;
 const svg=$('canvas'),ns='http://www.w3.org/2000/svg';
 const adopted=new Set(current().annotations.map(a=>a.model_suggestion?.candidate_id).filter(Boolean));
 for(const candidate of frame.missing||[]){
  if(adopted.has(candidate.candidate_id))continue;
  iconSvgModelBox(svg,candidate.box,'#ff9e64',true,candidate.candidate_id);
  const [cx,cy]=candidate.center||[(candidate.box[0]+candidate.box[2])/2,(candidate.box[1]+candidate.box[3])/2];
  const path=document.createElementNS(ns,'path');path.setAttribute('d',`M${cx-3},${cy}h6 M${cx},${cy-3}v6`);
  path.setAttribute('stroke','#ff9e64');path.setAttribute('stroke-width','1.2');path.style.pointerEvents='none';svg.append(path);
  const text=document.createElementNS(ns,'text');text.setAttribute('x',Math.max(1,Math.min(r.width-38,cx+5)));
  text.setAttribute('y',Math.max(9,cy-8));text.setAttribute('fill','#ffc49a');text.setAttribute('font-size','8');
  text.setAttribute('stroke','#101923');text.setAttribute('stroke-width','2');text.setAttribute('paint-order','stroke');
  text.textContent='? '+Number(candidate.confidence).toFixed(2);text.style.pointerEvents='none';svg.append(text);
 }
 const a=current().annotations[selected],{hint}=iconModelHintFor(r,a);
 if(hint){
  iconSvgModelBox(svg,hint.model_box,hint.status==='conflict'?'#ff7b86':'#79dcca',true);
  const [cx,cy]=[(hint.model_box[0]+hint.model_box[2])/2,(hint.model_box[1]+hint.model_box[3])/2];
  const text=document.createElementNS(ns,'text');text.setAttribute('x',Math.max(1,Math.min(r.width-50,cx+6)));
  text.setAttribute('y',Math.max(10,cy+14));text.setAttribute('fill',hint.status==='conflict'?'#ff9ca4':'#8cebd9');
  text.setAttribute('font-size','8');text.setAttribute('stroke','#101923');text.setAttribute('stroke-width','2');
  text.setAttribute('paint-order','stroke');text.textContent=`M ${Number(hint.confidence).toFixed(2)}`;
  text.style.pointerEvents='none';svg.append(text);
 }
}
function iconRenderModelAssist(){
 const panel=$('modelAssistPanel');panel.classList.toggle('hidden',!packet.model_assistance);
 if(!packet.model_assistance)return;
 const r=row(),a=current().annotations[selected],{frame,error:frameError}=iconModelFrame(r),{hint,error:hintError}=iconModelHintFor(r,a);
 const missing=frame?.missing||[],apply=$('applyModelHint'),revert=$('revertModelHint');
 const missingBox=$('modelMissing');missingBox.replaceChildren();
 if(!missing.length){const span=document.createElement('span');span.className='muted';span.textContent='本帧无“可能漏标”候选。';missingBox.append(span)}
 for(const [index,candidate] of missing.entries()){
  const adoptedAnn=current().annotations.find(item=>item.model_suggestion?.candidate_id===candidate.candidate_id);
  const button=document.createElement('button');button.textContent=adoptedAnn?`已加入漏标候选 ${index+1}`:`可能漏标 ${index+1} · ${Number(candidate.confidence).toFixed(2)}`;
  button.className=adoptedAnn?'active':'';button.onclick=()=>{
   const existing=current().annotations.findIndex(item=>item.model_suggestion?.candidate_id===candidate.candidate_id);
   if(existing>=0){selected=existing;render();return}
   iconMissingAdopt(r,candidate);
  };missingBox.append(button);
 }
 apply.disabled=true;revert.disabled=true;$('modelAssistDetails').classList.add('hidden');
 if(!a){$('modelAssistInfo').textContent=`${frameError||''}${hintError||''}先选中头像框，可查看模型微调建议；“可能漏标”候选需点击后才成为标注框。`;return}
 const ring=iconHintFor(r,a).hint,applied=a.model_suggestion;
 const ringActive=!!(ring&&ring.status==='adjusted'&&(a.visual_refinement?.applied||iconSameBox(a.box,ring.box)));
 const canApply=hint&&hint.status==='suggested'&&!ringActive&&iconSameBox(a.box,hint.original_box);
 apply.disabled=!canApply;
 const missingSelected=!!applied?.missing_candidate;
 revert.disabled=!(applied&&(missingSelected||(iconValidBox(applied.original_box,r)&&(!iconSameBox(a.box,applied.original_box)||applied.applied))));
 let status='暂无模型微调建议。';
 if(frameError||hintError)status=frameError||hintError;
 else if(missingSelected)status='此框由“可能漏标”候选点选生成，仍待核验。';
 else if(applied?.applied)status='已采用模型微调，仍待人工核验；可撤回模型建议。';
 else if(hint?.status==='conflict')status=`模型建议与圆环中心相差 ${hint.ring_center_distance_px?.toFixed(1)}px，标记为冲突；保留圆环建议，不自动采用。`;
 else if(hint&&ringActive)status='已有圆环微调建议优先；模型建议仅作对照，需先撤回圆环建议后才能主动采用。';
 else if(hint)status=`模型微调建议待采用（置信度 ${Number(hint.confidence).toFixed(2)}，中心差 ${Number(hint.center_distance_px).toFixed(1)}px）。`;
 else if(a.model_suggestion_reverted)status='模型建议已撤回；当前位置仍需核验。';
 if(hint&&!applied?.applied&&!iconSameBox(a.box,hint.original_box))status+=' 当前框已有人工修改，未覆盖。';
 $('modelAssistInfo').textContent=status;
 $('modelAssistDetails').classList.remove('hidden');
 $('modelAssistEvidence').textContent=JSON.stringify({model_summary:{model_sha256:packet.model_assistance.model_sha256,image_sha256:r.image_sha256},suggestion:hint,model_suggestion:applied||null,missing_suggestions:missing.length},null,2);
}
const iconRenderBase=render;
render=function(){
 iconRenderBase();
 const r=row(),a=current().annotations[selected],select=$('iconPlayer');
 Array.from($('objects').children).forEach((b,i)=>{
  const item=current().annotations[i],p=r.players.find(p=>p.player_id===item.player_id),
   hint=r.players.find(p=>p.player_id===item.rib_player_id);
  b.textContent=`头像 ${i+1}${p?' · '+p.name+' / '+p.agent:hint?' · RIB: '+hint.name+' / '+hint.agent:' · 身份未确认'}${item.model_suggestion?.applied?' · 模型待核验':''}`;
 });
 select.replaceChildren();
 const blank=document.createElement('option');blank.value='';blank.textContent='留空：只核验位置（身份可选）';select.append(blank);
 const lifeFiltered=packet.review_mode==='trajectory_reference'&&packet.review_group==='assisted';
 for(const p of r.players){if(lifeFiltered&&current().life_states?.[Number(p.slot)-1]!=='alive')continue;const opt=document.createElement('option');opt.value=p.player_id;opt.textContent=`${p.name} · ${p.agent} · 队伍 ${p.team}${a?.identity_candidates?.some(c=>c.player_id===p.player_id)?' · RIB 候选':''}`;select.append(opt)}
 if(lifeFiltered)blank.textContent='身份留空（仅可选择已标记存活的选手）';
 select.disabled=!a;$('acceptIdentity').disabled=!a;$('clearIdentity').disabled=!a;
 const candidates=a?.identity_candidates||[];
 select.value=a?.player_id||(a?.prefill_conflict||a?.identity_prefill_pending===false?'':candidates[0]?.player_id||'');
 $('acceptIdentity').disabled=!a||!select.value;
 select.onchange=()=>{$('acceptIdentity').disabled=!a||!select.value};
 const origin=a?.identity_prefill_pending?'RIB 预填位置与身份候选，等待人工确认。'
  :a?.proposal_method==='rib_projected_box_unreviewed'
  ?`RIB 位置生成，初始尺寸 ${a.initial_box_size_px}×${a.initial_box_size_px}px（估计），不是视觉检测。`
  :a?.raw_class?`视觉模型：${a.raw_class}${a.score!==undefined?' '+a.score.toFixed(2):''}。`:'手工补框。';
 $('iconEvidence').textContent=!a?'选中头像框可查看候选。':
  `${a.identity_reviewed?'身份已人工确认':'身份未确认'}。${origin}`+
  (candidates.length?' RIB 候选：'+candidates.map(c=>{const p=r.players.find(p=>p.player_id===c.player_id),timing=c.position_method==='linear_interpolation'?`线性插值，前后快照间隔 ${Math.round(c.interpolation_gap_ms)}ms，位移 ${Math.round(c.interpolation_distance_units)} 单位`:`最近快照偏差 ${Math.round(c.snapshot_delta_ms)}ms`;return `${p?.name} / ${p?.agent}，距离 ${c.distance_px.toFixed(1)}px，${timing}`}).join('；'):' 此框附近无 RIB 候选，可手工选择或留空。');
 $('ribRoster').replaceChildren();
 for(const p of r.rib_cues){const b=document.createElement('button');b.textContent=`${p.name} / ${p.agent} (${p.team})`;b.className=highlightedPlayer===p.player_id?'active':'';b.onclick=()=>{highlightedPlayer=highlightedPlayer===p.player_id?null:p.player_id;render()};$('ribRoster').append(b)}
 const conflictBox=$('prefillConflicts');conflictBox.replaceChildren();
 for(const conflict of r.prefill_conflicts||[]){
  const key=`${conflict.player_id}:${conflict.reason}`,label=document.createElement('label'),check=document.createElement('input');
  check.type='checkbox';check.checked=current().resolved_prefill_conflicts.includes(key);
  label.append(check,document.createTextNode(` 已核对 RIB 提示冲突：${conflict.player_id} · ${conflict.reason}`));
  check.onchange=()=>{checkpoint();const resolved=current().resolved_prefill_conflicts;if(check.checked){if(!resolved.includes(key))resolved.push(key)}else current().resolved_prefill_conflicts=resolved.filter(value=>value!==key);changed();render()};
  conflictBox.append(label);
 }
 if($('showRib').checked){
  const svg=$('canvas'),ns='http://www.w3.org/2000/svg';
  for(const cue of r.rib_cues){
   const [x,y]=cue.pixel,g=document.createElementNS(ns,'g');g.style.pointerEvents='none';
   const path=document.createElementNS(ns,'path');path.setAttribute('d',`M${x-4},${y}h8 M${x},${y-4}v8`);
   path.setAttribute('stroke',highlightedPlayer===cue.player_id?'#ffb76b':'#7db9ff');path.setAttribute('stroke-width','1.3');g.append(path);
   if(highlightedPlayer===cue.player_id){
    const text=document.createElementNS(ns,'text');text.setAttribute('x',Math.max(1,Math.min(r.width-95,x+6)));text.setAttribute('y',Math.max(12,y-7));
    text.setAttribute('fill','#ffcf92');text.setAttribute('font-size','10');text.setAttribute('stroke','#101923');text.setAttribute('stroke-width','2');text.setAttribute('paint-order','stroke');text.textContent=cue.name+' / '+cue.agent;g.append(text);
   }
   svg.append(g);
  }
 }
 iconRenderPreview();iconRenderRefinement();iconRenderModelOverlay(r);iconRenderModelAssist();
};
const iconLoadBase=load;
load=function(i){
 iconFlushTime();
 highlightedPlayer=null;iconLoadBase(i);
 iconTimeFrame=row().id;iconLastTick=performance.now();persist();
 const r=row();
 $('alignmentInfo').textContent=`RIB 行动时间 ${r.action_ms===null?'未知':(r.action_ms/1000).toFixed(3)+'s'} · 时间对齐误差上限 ${r.alignment_error_ms===null?'未知':Math.round(r.alignment_error_ms)+'ms'} · 地图标定 ${r.calibration_status==='candidate'?'仍需核验':r.calibration_status}`;
 $('initial').textContent=ribOnly
  ?`${packet.visual_hints?'新帧中清晰圆环已微调，其余保留 RIB 位置；已有草稿和人工记录保持原位。':'绿色框来自 RIB 位置，不代表人物一定可见。'}${packet.model_assistance?' 单类模型附加建议仍待核验：橙色虚线为“可能漏标”，点击后才成为标注框。':''}原始候选身份仍待人工确认。请核验位置、删去不可见人物的框；补漏时点圆形主体中心添加 18×18 框，方向箭头和长视野扇形不计入中心。`
  :'绿色框需要核验。RIB 十字仅供定位；补漏时点头像中心即可添加 18×18 框。未确认身份可以留空。';
};
$('showRib').onchange=render;
$('acceptIdentity').onclick=()=>{
 if(selected<0)return;
 const pid=$('iconPlayer').value,p=row().players.find(p=>p.player_id===pid);
 if(!p)return message('选择名单中的选手，或点“身份留空”。');
 if(packet.review_mode==='trajectory_reference'&&packet.review_group==='assisted'&&current().life_states?.[Number(p.slot)-1]!=='alive')return message('请先将该选手生命状态标记为存活。');
 if(current().annotations.some((a,i)=>i!==selected&&a.player_id===pid))return message('本帧已有此选手，请检查重复框或身份。');
 checkpoint();Object.assign(current().annotations[selected],{player_id:pid,agent:p.agent,team:p.team,identity_reviewed:true,identity_prefill_pending:false});
 changed();render();
};
$('clearIdentity').onclick=()=>{
 if(selected<0)return;
 checkpoint();Object.assign(current().annotations[selected],{player_id:null,agent:null,team:null,identity_reviewed:false,identity_prefill_pending:false});
 changed();render();
};
const iconCanvas=$('canvas'),iconBasePointerDown=iconCanvas.onpointerdown;
function setCenterAddMode(enabled){
 mode=enabled?'add':'select';
 $('addMode').classList.toggle('active',enabled);
 $('selectMode').classList.toggle('active',!enabled);
 if(enabled)message('请点击可见头像中心，添加固定 18×18 像素框。');
}
$('addMode').onclick=()=>setCenterAddMode(mode!=='add');
$('selectMode').onclick=()=>setCenterAddMode(false);
iconCanvas.onpointerdown=event=>{
 if(event.button!==0)return;
 const candidateId=event.target?.getAttribute?.('data-model-candidate');
 if(candidateId){
  const candidate=iconMissingFor(row(),candidateId);
  if(candidate){event.preventDefault();event.stopPropagation();iconMissingAdopt(row(),candidate);return}
 }
 if(mode!=='add')return iconBasePointerDown.call(iconCanvas,event);
 if(!$('showBoxes').checked)return message('请先显示标注框再编辑。');
 const r=row(),p=point(event),half=9;
 if(r.width<18||r.height<18)return message('源图小于 18×18 像素，无法添加固定尺寸框。');
 const cx=Math.max(half,Math.min(r.width-half,p[0])),cy=Math.max(half,Math.min(r.height-half,p[1]));
 checkpoint();
 const f=current();
 f.annotations.push({annotation_id:iconNewId(r),box:[cx-half,cy-half,cx+half,cy+half],class_name:'player_icon',
  occlusion:'unknown',instance_id:'',player_id:null,agent:null,team:null,identity_reviewed:false,
  proposal_method:'manual_center_18px'});
 selected=f.annotations.length-1;
 setCenterAddMode(false);
 changed();render();
 message('已添加 18×18 像素头像框；请核对位置、遮挡和身份。');
 event.preventDefault();
};
const iconBasePointerUp=iconCanvas.onpointerup;
iconCanvas.onpointerup=event=>{
 // The shared smoke editor deselects an unmoved click; keep it selected for the preview/keys.
 if(drag&&!drag.moved){history.pop();drag=null;render();return}
 iconBasePointerUp.call(iconCanvas,event);
};
const iconSaveBase=$('save').onclick;
$('save').onclick=()=>{
 if($('decision').value!=='uncertain'){
  if(!row().source_covered)return message('本帧无有效地图或对齐，请选不确定。');
  const required=(row().prefill_conflicts||[]).map(c=>`${c.player_id}:${c.reason}`);
  if(required.some(key=>!current().resolved_prefill_conflicts.includes(key)))return message('请先逐项核对并确认 RIB 提示冲突，或将本帧标为不确定。');
  if(current().annotations.some(a=>a.occlusion==='unknown'))return message('请判断所有框的遮挡程度。清晰画面可用“一键无遮挡”，再调整个别框。');
 }
 iconSaveBase();
};
$('download').onclick=()=>{
 persist();
 const reviews=Object.entries(state.frames).filter(([,f])=>f.status!=='draft').map(([id,f])=>({id,image_sha256:rows.get(id).image_sha256,...clone(f)}));
 const payload={version:packet.version,packet_id:packet.packet_id,reviews,progress:clone(state),...(packet.visual_hints?{visual_hints:clone(packet.visual_hints)}:{}),...(packet.model_assistance?{model_assistance:clone(packet.model_assistance)}:{})};
 const url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:'application/json'}));
 const a=document.createElement('a');a.href=url;a.download=`rib-player-review-${packet.packet_id.slice(0,12)}.json`;a.click();
 setTimeout(()=>URL.revokeObjectURL(url),2000);message(`已导出 ${reviews.length} 张核验记录和草稿。`);
};
function iconActivity(){
 const now=performance.now();iconFlushTime(now);
 if(!document.hidden&&document.hasFocus()){iconLastActivity=now;iconTimeRunning=true}
}
for(const type of ['pointerdown','pointermove','keydown','input','wheel'])document.addEventListener(type,iconActivity,{capture:true,passive:true});
function iconPauseTime(){iconFlushTime();iconTimeRunning=false;persist()}
function iconResumeTime(){iconLastTick=performance.now();iconLastActivity=iconLastTick;iconTimeRunning=!document.hidden&&document.hasFocus()}
document.addEventListener('visibilitychange',()=>{if(document.hidden)iconPauseTime();else iconResumeTime()});
window.addEventListener('blur',iconPauseTime);window.addEventListener('focus',iconResumeTime);
window.addEventListener('pagehide',iconPauseTime);window.addEventListener('pageshow',iconResumeTime);
let iconLastPersist=performance.now();
setInterval(()=>{
 const before=state.frames[iconTimeFrame]?.active_review_ms;iconFlushTime();
 if(performance.now()-iconLastPersist>=5000&&state.frames[iconTimeFrame]?.active_review_ms!==before){persist();iconLastPersist=performance.now()}
},1000);
