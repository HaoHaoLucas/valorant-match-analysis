// Independent reference mode on the existing editing canvas. No model/RIB payloads.
document.title='轨迹阶段 0 · 独立参考';
document.querySelector('h1').textContent=packet.kind==='clip'?'可选片段参考：阶段 0 无需额外标注':packet.kind==='landmark'?'独立地标：核验空间配准':'独立参考：标注可见头像圆心';
document.querySelector('header p:last-child').textContent='没有预测框或 RIB 提示。只根据源视频判断；无法判断的身份、圆心与生命状态保留未知。';
document.querySelector('details').innerHTML='<summary>标注标准与操作说明</summary><p>画框仅用于选中目标；圆心请在下方独立填写原生像素坐标，不能自动把框中心当真值。身份槽位为本视频稳定本地编号，见输入核验页。连续片段需观看完整区间并记录时间窗口；不把单张画面当连续身份真值。地标使用地图静态结构，六点以上分布于不同区域，不参与拟合。</p>';
$('addMode').textContent=packet.kind==='landmark'?'标出地标':'补画头像框';
$('decision').options[1].textContent='已核验可见目标 / 本片段';
$('decision').options[2].textContent='已核验无可见目标（有效小地图）';
$('decision').options[3].textContent='不可判，保留原因';
document.querySelector('label:has(#complete)').lastChild.textContent=' 已检查完整源帧 / 完整片段';
$('instance').parentElement.firstChild.textContent=packet.kind==='landmark'?'稳定地标 ID':'跨帧目标 ID（可选）';
$('instance').placeholder='例如 landmark-01；同一物理地标在不同帧保持一致';
document.querySelector('footer').textContent='导出后经本地命令校验导入。此页面不会训练模型，不会改动旧人工记录。';
const toolsPanel=document.createElement('div');
toolsPanel.innerHTML='<hr><label><input id="refCenter" type="checkbox"> 圆心 / 地标点可判定</label><div class="numbers"><label>中心 X<input id="refX" type="number" step="0.1"></label><label>中心 Y<input id="refY" type="number" step="0.1"></label><label>地图 X %<input id="mapX" type="number" step="0.01"></label><label>地图 Y %<input id="mapY" type="number" step="0.01"></label></div><label>稳定选手槽位<select id="refSlot"><option value="">未知</option></select></label>';
$('objects').after(toolsPanel);
for(let i=1;i<=10;i++){const o=document.createElement('option');o.value=i;o.textContent=`本地选手 ${i}`;$('refSlot').append(o)}
if(packet.kind!=='landmark'){for(const id of ['mapX','mapY'])$(id).parentElement.classList.add('hidden')}
else $('refSlot').parentElement.classList.add('hidden');
if(packet.kind==='landmark'){
 const p=document.createElement('p');p.textContent='规范地图：选中地标后点击对应位置，填入地图百分比坐标。原生地标点请在上方填写。';toolsPanel.append(p);
 const overview=document.createElement('img');overview.id='referenceOverview';overview.alt='规范地图地标参考';overview.style.maxWidth='100%';toolsPanel.append(overview);
 overview.onclick=e=>{if(selected<0)return message('先选择原生图中的地标框。');const b=overview.getBoundingClientRect();$('mapX').value=((e.clientX-b.left)/b.width*100).toFixed(3);$('mapY').value=((e.clientY-b.top)/b.height*100).toFixed(3);updatePoint()};
}
const detail=document.createElement('div');
detail.innerHTML='<p><a id="fullFrame" target="_blank" rel="noopener">打开完整原生帧（HUD / 名字 / 生命状态）</a></p><label>小地图状态<select id="viewStatus"><option value="unknown">未判定</option><option value="valid">可见且布局适用</option><option value="invalid">隐藏 / 遮挡 / 无法配准</option></select></label><details open><summary>十名选手生命状态（按输入页稳定编号）</summary><div id="lifeList" class="numbers"></div></details><div id="clipFields"><label><input id="watched" type="checkbox"> 已观看整个片段</label><label>实际场景<select id="scenario"><option value="unknown">无法判定</option><option value="ordinary">普通移动</option><option value="crowded">拥挤 / 交叉</option><option value="combat">交战</option><option value="invalid_view">布局失效 / 转场</option><option value="occlusion">遮挡</option></select></label><label><input id="noneFound" type="checkbox"> 已检查，未发现边界变化</label><p>时间窗口使用源视频秒数。空边界列表不能当作完成；请勾选“已检查，未发现”，或填写带说明的边界。</p><div id="boundaries"></div><button id="addBoundary">增加边界窗口</button></div><label id="landmarkFlag"><input id="independent" type="checkbox"> 这些静态地标是评分点，未参与配准拟合，至少六个且分散分布</label>';
$('decision').parentElement.before(detail);
if(packet.kind!=='clip')$('clipFields').classList.add('hidden');
if(packet.kind!=='landmark')$('landmarkFlag').classList.add('hidden');
for(let i=0;i<10;i++){const label=document.createElement('label');label.textContent=`选手 ${i+1}`;const s=document.createElement('select');s.id=`life${i}`;for(const[v,t]of[['unknown','未知'],['alive','存活'],['dead','死亡']]){const o=document.createElement('option');o.value=v;o.textContent=t;s.append(o)}label.append(s);$('lifeList').append(label);s.onchange=()=>{current().life_states[i]=s.value;changed()}}
const refCurrent=current;
current=function(){
 const r=row();if(!state.frames[r.id]&&r.initial_review)state.frames[r.id]=clone(r.initial_review);
 const f=refCurrent();f.life_states??=Array(10).fill('unknown');f.boundaries??=[];f.view_status??='unknown';f.scenario??='unknown';f.clip_fully_watched??=false;f.boundaries_checked_none_found??=false;f.independent_landmarks??=false;f.landmark_role=packet.kind==='landmark'?'scoring_only':f.landmark_role;f.review_seconds??=0;
 for(const a of f.annotations){a.class_name=packet.kind==='landmark'?'landmark':'player_icon';a.center_readable??=false;a.center_px??=null;a.player_slot??=null;a.map_point??=null}
 return f;
};
const refRender=render;
render=function(){
 refRender();const a=current().annotations[selected];
 Array.from($('objects').children).forEach((b,i)=>b.textContent=`${packet.kind==='landmark'?'地标':'头像'} ${i+1}`);
 for(const id of ['refCenter','refX','refY','refSlot','mapX','mapY'])$(id).disabled=!a;
 $('refCenter').checked=!!a?.center_readable;$('refX').value=a?.center_px?.[0]??'';$('refY').value=a?.center_px?.[1]??'';
 $('refSlot').value=a?.player_slot??'';$('mapX').value=a?.map_point?.[0]??'';$('mapY').value=a?.map_point?.[1]??'';
 if(a?.center_readable&&a.center_px&&$('showBoxes').checked){const e=document.createElementNS('http://www.w3.org/2000/svg','circle');e.setAttribute('cx',a.center_px[0]);e.setAttribute('cy',a.center_px[1]);e.setAttribute('r',2);e.setAttribute('fill','#ff74dc');e.style.pointerEvents='none';$('canvas').append(e)}
};
function updatePoint(){if(selected<0)return;checkpoint();const a=current().annotations[selected];a.center_readable=$('refCenter').checked;a.center_px=a.center_readable&&$('refX').value!==''&&$('refY').value!==''?[Number($('refX').value),Number($('refY').value)]:null;a.player_slot=$('refSlot').value?Number($('refSlot').value):null;a.map_point=$('mapX').value!==''&&$('mapY').value!==''?[Number($('mapX').value),Number($('mapY').value)]:null;changed()}
for(const id of ['refCenter','refX','refY','refSlot','mapX','mapY'])$(id).onchange=updatePoint;
function renderBoundaries(){
 $('boundaries').replaceChildren();current().boundaries.forEach((b,i)=>{const line=document.createElement('div');line.className='panel';
 const sel=document.createElement('select');for(const[v,t]of[['life_change','生命变化'],['occlusion','遮挡'],['identity','身份'],['invalid_view','布局失效']]){const o=document.createElement('option');o.value=v;o.textContent=t;sel.append(o)}sel.value=b.kind;sel.onchange=()=>{b.kind=sel.value;changed()};line.append(sel);
 for(const[k,t]of[['earliest_ms','最早源秒'],['latest_ms','最晚源秒'],['note','变化内容 / 选手 / 证据']]){const l=document.createElement('label');l.textContent=t;const input=document.createElement('input');input.type=k==='note'?'text':'number';input.step='.001';input.value=k==='note'?b[k]:(b[k]/1000);input.onchange=()=>{b[k]=k==='note'?input.value:Number(input.value)*1000;changed()};l.append(input);line.append(l)}
 const del=document.createElement('button');del.textContent='删除窗口';del.onclick=()=>{checkpoint();current().boundaries.splice(i,1);changed();renderBoundaries()};line.append(del);$('boundaries').append(line)});
}
$('addBoundary').onclick=()=>{checkpoint();current().boundaries.push({kind:'identity',earliest_ms:row().video_ms,latest_ms:row().video_ms,note:''});changed();renderBoundaries()};
for(const[id,key,checkbox]of [['viewStatus','view_status',false],['scenario','scenario',false],['watched','clip_fully_watched',true],['noneFound','boundaries_checked_none_found',true],['independent','independent_landmarks',true]])$(id).onchange=()=>{current()[key]=checkbox?$(id).checked:$(id).value;changed()};
let enteredAt=performance.now();
const refLoad=load;
load=function(i){if(packet.images[index]&&state.frames[row().id])current().review_seconds+=(performance.now()-enteredAt)/1000;refLoad(i);enteredAt=performance.now();const f=current();$('fullFrame').href=row().full_image_url;if($('referenceOverview'))$('referenceOverview').src=row().overview_url||'';const migrated=f.migrated_from?`已从 ${f.migrated_from.batch_id} 迁移；原审核人 ${f.reviewer}，原审核时间 ${f.reviewed_at}；无需重标。 `:'';$('initial').textContent=migrated+(packet.review_group==='assisted'?'辅助线索不是参考。修改已确认内容后会回到草稿，须重新确认。':'无提示参考：初始标注为空。已导入的人工修订可继续修改；缺少目标不等于无目标。');$('viewStatus').value=f.view_status;$('scenario').value=f.scenario;$('watched').checked=f.clip_fully_watched;$('noneFound').checked=!!f.boundaries_checked_none_found;$('independent').checked=f.independent_landmarks;for(let j=0;j<10;j++)$(`life${j}`).value=f.life_states[j];renderBoundaries()};
$('save').onclick=()=>{
 const f=current(),status=$('decision').value,reviewer=$('reviewer').value.trim();
 if(!reviewer)return message('请填写核验者。');if(status==='draft')return message('请选择结论。');
 if(status==='uncertain'&&!f.note.trim())return message('请说明无法判断的原因。');
 if(status!=='uncertain'&&!$('complete').checked)return message('请确认已检查完整源帧 / 片段。');
 if(status!=='uncertain'&&f.view_status!=='valid'&&packet.kind!=='clip')return message('布局无效或未知的帧请保留不可判。');
 if(status==='negative'&&f.annotations.length)return message('无目标结论不能有标注框。');
 if(status==='confirmed'&&packet.kind!=='clip'&&!f.annotations.length)return message('请标注可见目标。');
 if(f.annotations.some(a=>a.center_readable&&!a.center_px))return message('请填写可判定的圆心 / 地标坐标。');
 if(status==='confirmed'&&packet.kind==='landmark'&&(f.annotations.length<6||!f.independent_landmarks||f.annotations.some(a=>!a.instance_id||!a.center_px||!a.map_point)))return message('至少六个独立地标，各填 ID、原生坐标与地图百分比坐标。');
 if(packet.kind==='clip'&&!f.clip_fully_watched)return message('请先观看整个片段。');
 if(packet.kind==='clip'&&status!=='uncertain'){const noted=f.boundaries.some(b=>String(b.note||'').trim());if(f.boundaries_checked_none_found&&f.boundaries.length)return message('已选择未发现边界时不能同时保留边界。');if(!f.boundaries_checked_none_found&&!noted)return message('请选择已检查、未发现边界，或填写带说明的边界。');}
 f.review_seconds+=(performance.now()-enteredAt)/1000;enteredAt=performance.now();
 Object.assign(f,{status,reviewer,reviewer_type:'human',reviewed_at:new Date().toISOString(),fully_checked:status!=='uncertain'});persist();message('已保存本地参考；请导出并通过命令导入。');
};
// Full source files have no preview timestamp table. Seek by the source frame period.
const refStep=stepFrame;
stepFrame=function(direction){if(row().clip?.frame_times?.length)refStep(direction);else seek(video.currentTime+direction*1001/60000)};
const refDownload=$('download').onclick;
$('download').onclick=()=>{current().review_seconds+=(performance.now()-enteredAt)/1000;enteredAt=performance.now();refDownload()};
