// Display-only assisted HUD controls; frozen packets and reference identities stay unchanged.
for(const r of packet.images) if(lifeHints[r.id]) r.life_assistance=lifeHints[r.id];
document.querySelector('header p:last-child').textContent='框与生命状态是辅助预填，请对照原画面确认；看不清保留未知。';
$('lifeList').replaceChildren();
const lifeStyle=document.createElement('style');lifeStyle.textContent='#lifeList{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:12px}#lifeList label{min-width:0;overflow-wrap:anywhere}#lifeList select{width:100%;min-width:0}.lifeSide{display:flex;flex-direction:column;gap:10px}.lifeSlotName{font-size:13px}';document.head.append(lifeStyle);
for(let side=0;side<2;side++){const col=document.createElement('div');col.className='lifeSide';const heading=document.createElement('strong');heading.textContent=side?'右侧 · 6–10':'左侧 · 1–5';col.append(heading);$('lifeList').append(col);
 for(let j=0;j<5;j++){const i=side*5+j,label=document.createElement('label');label.id=`lifeLabel${i}`;const title=document.createElement('span');title.id=`lifeTitle${i}`;title.textContent=`${i+1}`;label.append(title);const binding=document.createElement('select');binding.id=`lifeBinding${i}`;binding.className='lifeSlotName';label.append(binding);const s=document.createElement('select');s.id=`life${i}`;for(const[v,t]of[['unknown','未知'],['alive','存活'],['dead','死亡']]){const o=document.createElement('option');o.value=v;o.textContent=t;s.append(o)}label.append(s);col.append(label);
 s.onchange=()=>{const slot=lifeSlot(i);if(slot){current().life_states[slot-1]=s.value;changed()}};
 binding.onchange=()=>{const f=current(),slot=Number(binding.value)||null;if(slot&&f.life_screen_slots.some((v,k)=>k!==i&&v===slot)){message('该选手已对应另一个位置，请先将原位置设为未对应。');renderLives();return}f.life_screen_slots[i]=slot;changed();renderLives()};
 }}
function lifeSlot(i){return row().life_assistance?current().life_screen_slots[i]:i+1}
const fillLife=document.createElement('button');fillLife.id='fillLifeHints';fillLife.textContent='用辅助候选补全未知生命状态';$('lifeList').after(fillLife);
fillLife.onclick=()=>{const hint=row().life_assistance;if(!hint)return;checkpoint();const f=current();let count=0;for(const s of hint.slots)if(s.player_slot&&f.life_states[s.player_slot-1]==='unknown'&&s.value!=='unknown'){f.life_states[s.player_slot-1]=s.value;count++}if(count){f.life_hint_provenance=clone(hint.provenance);changed()}renderLives();message(`补入 ${count} 个待确认状态；已有存活/死亡填写保持不变。`)};
function renderLives(){const f=current(),hint=row().life_assistance;
 fillLife.hidden=!hint;
 $('lifeList').parentElement.querySelector('summary').textContent=hint?'生命状态 · 左上到下 1–5，右上到下 6–10（预填待确认）':'生命状态 · 固定选手编号（尚无画面位置映射）';
 for(let i=0;i<10;i++){const slot=lifeSlot(i),select=$(`life${i}`),binding=$(`lifeBinding${i}`);binding.hidden=!hint;binding.replaceChildren();if(hint){const empty=new Option('未对应选手', '');binding.append(empty);for(const p of hint.roster)binding.append(new Option(`${p.name||'未知'} · ${p.agent||'未知'}（固定 ${p.player_slot}）`,p.player_slot));binding.value=slot||''}
 $(`lifeTitle${i}`).textContent=hint?`${i+1} · ${i<5?'左':'右'}侧第 ${i%5+1} 位`:`固定选手 ${i+1}`;select.disabled=hint&&!slot;select.value=slot?f.life_states[slot-1]:'unknown';}
 for(const option of $('refSlot').options){const slot=Number(option.value);if(!slot)continue;const p=hint?.roster.find(p=>p.player_slot===slot),screen=hint?f.life_screen_slots.indexOf(slot):-1;option.textContent=p?`${p.name} · ${screen>=0?'画面 '+(screen+1):'画面位置未知'}（固定 ${slot}）`:`本地选手 ${slot}`}
}

const baseLifeCurrent=current;
current=function(){
 const r=row(),previous=state.frames[r.id]||r.initial_review;
 const needsLife=previous?.life_states==null;
 const f=baseLifeCurrent(),hint=r.life_assistance;
 if(hint){
  if(!f.life_screen_slots){f.life_screen_slots=hint.slots.map(s=>s.player_slot);f.life_screen_provenance=clone(hint.provenance)}
  if(needsLife&&f.status==='draft'){for(const s of hint.slots)if(s.player_slot)f.life_states[s.player_slot-1]=s.value;f.life_hint_provenance=clone(hint.provenance)}
 }
 return f;
};
const baseLifeLoad=load;
load=function(i){baseLifeLoad(i);renderLives()};
