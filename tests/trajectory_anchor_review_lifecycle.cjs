const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const setup=`
class Element {
 constructor(value=''){this.value=value;this.options=[];this.disabled=false;this.checked=false;this.style={};this.textContent='';}
 before(){} querySelector(){return new Element();}
 append(o){this.options.push(o);if(this.options.length===1)this.value=o.value;}
 replaceChildren(){this.options=[];this.value='';}
}
const elements=Object.fromEntries(['candidate','detail','confirm','capture','export','player','map','candidateStatus','mapFrameConfirm','mapPartition'].map(id=>[id,new Element()]));
elements.map.value='split';elements.mapPartition.value='confirmed_map';
const document={getElementById:id=>elements[id],createElement:()=>new Element()},$=id=>elements[id];
const splitCandidate={candidate_id:'s1',map_partition:'confirmed_map',video_ms:1000,quality:{score:9}};
const D={draft:{maps:{split:[{player_uid:'s0'},{player_uid:'s1'}],haven:[{player_uid:'h0'}]},anchor_sets:{split:{candidates:[splitCandidate]}}},sources:{split:{video:'file:///split.mp4'},haven:{video:'file:///haven.mp4'}}};
let draws=0,exports=0,alerts=[],picked=null;
const V={currentSrc:'',readyState:0,videoWidth:0,currentTime:0,seeking:false,paused:true,style:{},pause(){this.paused=true;},getAttribute(){return this.src;},removeAttribute(){this.src='';},load(){this.currentSrc='';this.currentTime=0;this.readyState=0;this.videoWidth=0;}};
const C={width:1920,height:1080,onclick(){picked={position:[20,20],video_ms:1000,round_uid:'r'};}};
function frame(){draws++;C.width=1920;C.height=1080;}
function player(){return D.draft.maps[$('map').value].find(p=>p.player_uid===$('player').value);}
function detail(){}function selectMap(){}function selectPlayer(){}function selectCandidate(){}
$('export').onclick=()=>exports++;
function alert(s){alerts.push(s);}
function decode(){V.currentSrc=D.sources[$('map').value].video;V.currentTime=1;V.readyState=2;V.videoWidth=1920;V.seeking=false;V.paused=true;frame();}
`;
const script=fs.readFileSync(path.join(__dirname,'../src/vod_enrichment/trajectory_anchor_review.js'),'utf8');
const context=vm.createContext({assert});
vm.runInContext(setup+'\n'+script,context);
vm.runInContext(`
decode();assert.equal(selectedEvidence.map_uid,'split');C.onclick({});assert.ok(picked);assert.equal($('confirm').disabled,false);
$('map').value='haven';selectMap();
function assertEmpty(){assert.equal(C.width,0);assert.equal(C.height,0);assert.equal(picked,null);assert.equal(selectedEvidence,null);assert.equal(V.src,'');assert.equal(V.style.visibility,'hidden');assert.equal($('confirm').disabled,true);assert.equal($('capture').disabled,true);assert.ok($('candidateStatus').textContent.includes('无候选'));assert.ok(!$('candidateStatus').textContent.includes('quality'));assert.equal(JSON.parse($('detail').textContent).source_pts_ms,null);}
assertEmpty();const before=draws;V.onseeked();V.onloadeddata();frame();assert.equal(draws,before);assertEmpty();
$('confirm').onclick();$('export').onclick();assert.equal(exports,0);assert.equal(alerts.length,2);assert.ok(!player().verified);
$('map').value='split';selectMap();decode();assert.equal(selectedEvidence.map_uid,'split');assert.ok(C.width>0);
C.onclick({});$('player').value='s1';selectPlayer();assert.equal(picked,null);assert.equal($('confirm').disabled,true);assert.equal(selectedEvidence.player_uid,'s1');
$('mapPartition').value='template_match_map_time_unconfirmed';selectMapPartition();assertEmpty();V.onseeked();V.onloadeddata();assertEmpty();$('export').onclick();assert.equal(exports,0);
$('mapPartition').value='confirmed_map';selectMapPartition();decode();assert.equal(selectedEvidence.candidate_id,'s1');assert.ok(C.width>0);assert.ok($('candidateStatus').textContent.includes('quality'));assert.equal(picked,null);
`,context);
console.log('Evidence lifecycle regression passed');
