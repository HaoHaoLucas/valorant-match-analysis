// Embedded in the standalone review; each selection owns its decoded evidence.
const partitionLabel=document.createElement('label');partitionLabel.innerHTML='地图时段分区<select id="mapPartition"><option value="confirmed_map">已确认地图时段</option><option value="template_match_map_time_unconfirmed">模板匹配，地图时段待确认</option></select>';$('candidate').before(partitionLabel);
const intervals=document.createElement('details');intervals.innerHTML='<summary>地图时段待确认候选：只确认支持帧，不推定帧间区间</summary><pre></pre>';intervals.querySelector('pre').textContent=JSON.stringify(D.draft.map_interval_proposals,null,2);$('detail').before(intervals);
const mapLabel=document.createElement('label');mapLabel.innerHTML='<input type="checkbox" id="mapFrameConfirm">已确认当前候选原生帧属于所选地图（不确认帧间未知区间）';$('confirm').before(mapLabel);
let activeCandidate=null,selectedEvidence=null;
const originalFrame=frame,originalClick=C.onclick,originalExport=$('export').onclick;
detail=function(){const p=player();$('detail').textContent=JSON.stringify({map_uid:$('map').value,player_uid:p?.player_uid,selected_frame:selectedEvidence,source_pts_ms:selectedEvidence?.video_ms??null,picked,confirmed:D.draft.maps[$('map').value].filter(p=>p.verified).length},null,2);};
function clearEvidence(message){
 picked=null;selectedEvidence=null;C.width=0;C.height=0;V.style.visibility='hidden';
 $('candidateStatus').textContent=message;$('mapFrameConfirm').checked=false;
 $('confirm').disabled=true;$('capture').disabled=true;detail();
}
function currentCandidate(){return D.draft.anchor_sets?.[$('map').value]?.candidates.find(c=>c.candidate_id===$('candidate').value&&c.map_partition===$('mapPartition').value);}
function evidenceMatches(){return !!(activeCandidate&&selectedEvidence&&activeCandidate===currentCandidate()&&selectedEvidence.map_uid===$('map').value&&selectedEvidence.player_uid===$('player').value&&selectedEvidence.candidate_id===activeCandidate.candidate_id&&V.currentSrc===D.sources[$('map').value].video&&Math.abs(V.currentTime*1000-activeCandidate.video_ms)<=40&&V.readyState>=2&&!V.seeking&&V.paused);}
frame=function(){
 const c=currentCandidate();
 if(!c||c!==activeCandidate||V.currentSrc!==D.sources[$('map').value].video||!V.videoWidth||V.readyState<2||V.seeking||!V.paused||Math.abs(V.currentTime*1000-c.video_ms)>40)return;
 originalFrame();selectedEvidence={map_uid:$('map').value,player_uid:$('player').value,candidate_id:c.candidate_id,video_ms:V.currentTime*1000};V.style.visibility='visible';
 $('candidateStatus').textContent='机器清晰度候选，身份尚未人工确认；quality='+JSON.stringify(c.quality);
 $('capture').disabled=false;$('confirm').disabled=!picked;detail();
};
function seekSelectedCandidate(){if(activeCandidate&&V.readyState>=1)V.currentTime=activeCandidate.video_ms/1000;}
selectCandidate=function(){
 V.pause();activeCandidate=null;clearEvidence('正在加载当前候选原生帧');activeCandidate=currentCandidate();
 if(!activeCandidate){V.removeAttribute('src');V.load();clearEvidence('当前地图或分区无候选，无法确认或导出初始化');return;}
 const source=D.sources[$('map').value].video;
 if(V.getAttribute('src')!==source){V.src=source;V.load();}else{seekSelectedCandidate();frame();}
};
selectPlayer=function(){
 V.pause();activeCandidate=null;clearEvidence('正在切换选手');$('candidate').replaceChildren();
 const set=D.draft.anchor_sets?.[$('map').value],p=player(),part=$('mapPartition').value;
 const ranked=(p.proposals||[]).filter(c=>c.map_partition===part);
 const candidates=ranked.length?ranked:(set?.candidates||[]).filter(c=>c.map_partition===part);
 for(const c of candidates){const o=document.createElement('option');o.value=c.candidate_id;o.textContent=(c.video_ms/1000).toFixed(3)+'s / '+(c.quality?.score??'?');$('candidate').append(o);}
 selectCandidate();
};
selectMap=function(){
 V.pause();activeCandidate=null;clearEvidence('正在切换地图');V.removeAttribute('src');V.load();$('player').replaceChildren();
 for(const p of D.draft.maps[$('map').value]){const o=document.createElement('option');o.value=p.player_uid;o.textContent=p.player_uid;$('player').append(o);}
 selectPlayer();
};
function selectMapPartition(){selectPlayer();}
$('map').onchange=selectMap;$('player').onchange=selectPlayer;$('candidate').onchange=selectCandidate;$('mapPartition').onchange=selectMapPartition;
$('capture').onclick=frame;V.onloadedmetadata=seekSelectedCandidate;V.onloadeddata=frame;V.onseeked=frame;V.onpause=frame;
V.onseeking=()=>clearEvidence(activeCandidate?'正在加载当前候选原生帧':'当前地图或分区无候选，无法确认或导出初始化');
V.onplay=()=>clearEvidence('请暂停并返回所选候选原生帧');
C.onclick=e=>{if(!evidenceMatches()){clearEvidence('当前原生帧尚未加载，请重新选择候选');return;}originalClick(e);$('confirm').disabled=!picked;};
$('export').onclick=()=>{if(!$('candidate').options.length||!currentCandidate()){alert('当前地图或分区无候选，无法导出初始化');return;}originalExport();};
$('confirm').onclick=()=>{
 if(!evidenceMatches()){alert('当前候选原生帧尚未加载，无法确认');return;}
 if(!picked){alert('请先暂停并点击实际圆心');return;}
 const c=currentCandidate();
 picked={...picked,candidate_id:c.candidate_id,video_ms:c.video_ms,source_seek_ms:V.currentTime*1000};
 if(!picked.round_uid||c.map_partition==='template_match_map_time_unconfirmed'){
  if(!$('mapFrameConfirm').checked){alert('回合外模板需要确认当前原生帧属于此地图');return;}
  picked={...picked,scope:'map_identity',candidate_id:c.candidate_id,video_ms:c.video_ms,source_seek_ms:V.currentTime*1000,round_uid:null,map_frame_confirmed:true,map_interval_confirmed:false};
 }
 Object.assign(player(),{anchor:picked,verified:true,label_source:'human_initialization',assisted_exposure:true});picked=null;$('mapFrameConfirm').checked=false;$('confirm').disabled=true;detail();
};
selectMap();
