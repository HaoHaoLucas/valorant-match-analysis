// Paired manual scoring points; no calibration or model suggestions.
(() => {
 if(packet.kind!=='landmark')return;
 document.title='独立地标 · 对应点标注';
 document.querySelector('h1').textContent='独立地标：点选两张地图中的同一位置';
 document.querySelector('header p:last-child').textContent='每帧至少 6 个分散的固定地标。同一物理位置跨帧使用同一 ID；这些点只用于独立评分，不参与拟合。';
 document.querySelector('details').innerHTML='<summary>如何标注地标</summary><p>① 点击左图墙角、通道拐角等固定位置。② 在右侧标准地图点击同一位置。③ 给地标起稳定 ID，例如 b入口拐角；同一位置跨帧复用 ID。重复至少 6 次，覆盖地图不同区域。</p><p>不标头像、技能、Spike、文字或视野扇形。看不清或无法对应时，保留不确定并说明原因。右图不会根据现有配准自动推荐位置。</p>';
 document.querySelector('main > section:first-child > h2').textContent='① 视频小地图：点击添加地标';
 const right=document.querySelector('main > section:nth-child(2)');
 for(const el of [...right.children]) if(el.tagName==='VIDEO'||el.tagName==='H2'||el.classList.contains('bar')||el.classList.contains('muted')||el.id==='videoTime'||el.id==='original'||el.id==='videoError')el.classList.add('hidden');
 const mapPanel=document.createElement('div');mapPanel.innerHTML='<h2>② 标准地图：点击配对同一地标</h2><p>先选左图地标，再点击这里。数字对应左图地标编号。</p><div id="landmarkMap" style="position:relative;width:100%"></div><p id="landmarkCount" role="status"></p>';
 right.prepend(mapPanel);
 const overview=$('referenceOverview');overview.style.cssText='display:block;width:100%;height:auto';overview.draggable=false;
 $('landmarkMap').append(overview);
 const overlay=document.createElementNS('http://www.w3.org/2000/svg','svg');overlay.style.cssText='position:absolute;inset:0;width:100%;height:100%;pointer-events:none';overlay.setAttribute('viewBox','0 0 100 100');overlay.setAttribute('preserveAspectRatio','none');$('landmarkMap').append(overlay);
 $('refX').parentElement.parentElement.parentElement.querySelectorAll(':scope > p').forEach(p=>p.remove());
 for(const id of ['x1','y1','x2','y2','occlusion','refSlot','refCenter'])$(id).parentElement.classList.add('hidden');
 $('refX').parentElement.firstChild.textContent='视频点 X（像素）';$('refY').parentElement.firstChild.textContent='视频点 Y（像素）';
 $('lifeList').closest('details').classList.add('hidden');
 $('fullFrame').textContent='查看完整视频源帧（可选）';
 $('instance').parentElement.firstChild.textContent='地标 ID（同一位置跨帧保持一致）';
 const ids=document.createElement('datalist');ids.id='landmarkIds';document.body.append(ids);$('instance').setAttribute('list',ids.id);
 $('addMode').textContent='添加地标点';$('selectMode').textContent='选择 / 移动地标点';$('remove').textContent='删除所选地标';
 document.querySelector('label:has(#showBoxes)').lastChild.textContent=' 显示地标点';
 $('decision').options[1].textContent='确认地标配对完整';$('decision').options[2].hidden=true;
 $('complete').parentElement.lastChild.textContent=' 已核对所有地标的两侧对应位置';
 $('save').textContent='保存本张地标核验';$('note').placeholder='无法配对、遮挡或其他需要说明的问题';
 const count=$('landmarkCount');
 function dot(svg,x,y,n,color){const ns='http://www.w3.org/2000/svg';const c=document.createElementNS(ns,'circle');c.setAttribute('cx',x);c.setAttribute('cy',y);c.setAttribute('r',svg===overlay?1:2);c.setAttribute('fill',color);c.style.pointerEvents='none';svg.append(c);const t=document.createElementNS(ns,'text');t.setAttribute('x',x+2);t.setAttribute('y',y-2);t.setAttribute('font-size',svg===overlay?'3':'7');t.setAttribute('fill',color);t.style.pointerEvents='none';t.textContent=n;svg.append(t);}
 const baseRender=render;
 render=function(){baseRender();overlay.replaceChildren();const aa=current().annotations;
  for(const rect of $('canvas').querySelectorAll('rect'))rect.style.display='none';
  aa.forEach((a,i)=>{const color=i===selected?'#ffe179':'#68e9c3';if(a.center_px&&$('showBoxes').checked)dot($('canvas'),...a.center_px,i+1,color);if(a.map_point)dot(overlay,...a.map_point,i+1,color);const b=$('objects').children[i];if(b)b.textContent=`${i+1}. ${a.instance_id||'未命名'} · ${a.map_point?'已配对':'待点右图'}`;});
  const paired=aa.filter(a=>a.center_px&&a.map_point&&a.instance_id.trim()).length;
  count.textContent=`本张 ${aa.length} 个地标，完整配对 ${paired} 个；至少需要 6 个，并分散覆盖地图。`;
  ids.replaceChildren();const names=new Set(Object.values(state.frames).flatMap(f=>(f.annotations||[]).map(a=>a.instance_id)).filter(Boolean));for(const name of names){const o=document.createElement('option');o.value=name;ids.append(o);}
 };
 function setNative(a,p){a.center_px=p;a.center_readable=true;a.box=[Math.max(0,p[0]-2),Math.max(0,p[1]-2),Math.min(row().width,p[0]+2),Math.min(row().height,p[1]+2)];}
 $('canvas').onpointerdown=e=>{if(e.button!==0)return;e.preventDefault();const p=point(e);checkpoint();
  const nearest=current().annotations.findIndex(a=>a.center_px&&Math.hypot(a.center_px[0]-p[0],a.center_px[1]-p[1])<5);
  if(mode==='select'&&nearest>=0)selected=nearest;
  else if(mode==='select'&&selected>=0)setNative(current().annotations[selected],p);
  else {selected=current().annotations.length;let n=1;const used=new Set(current().annotations.map(a=>a.instance_id));while(used.has('landmark-'+String(n).padStart(2,'0')))n++;const a={class_name:'landmark',occlusion:'none',instance_id:'landmark-'+String(n).padStart(2,'0'),center_readable:true,center_px:p,player_slot:null,map_point:null};setNative(a,p);current().annotations.push(a);}
  changed();render();message('现在点击右侧标准地图中的同一位置。');};
 $('canvas').onpointermove=null;$('canvas').onpointerup=null;$('canvas').onpointercancel=null;
 overview.onclick=e=>{if(selected<0)return message('请先在左图添加或选择一个地标。');checkpoint();const b=overview.getBoundingClientRect();current().annotations[selected].map_point=[(e.clientX-b.left)/b.width*100,(e.clientY-b.top)/b.height*100];changed();render();};
 const oldLoad=load;load=function(i){const result=oldLoad(i);$('initial').textContent='手工点选静态地标；没有模型或 RIB 预填。';$('hint').textContent='同一物理地标跨帧使用相同 ID；评分点不得参与配准拟合。';$('video').pause();return result;};
 $('decision').onchange=()=>{const value=$('decision').value,complete=$('complete').checked;changed();$('decision').value=value;$('complete').checked=complete;};
 const oldSave=$('save').onclick;$('save').onclick=()=>{const a=current().annotations;if($('decision').value==='confirmed'){
  if(a.length<6||a.some(p=>!p.center_readable||!p.center_px||!p.map_point||!p.instance_id.trim()))return message('至少 6 个完整地标：需填写 ID 并点选两侧对应位置。');
  if(new Set(a.map(p=>p.instance_id.trim())).size!==a.length)return message('本张地标 ID 不能重复。');
  const xs=a.map(p=>p.center_px[0]),ys=a.map(p=>p.center_px[1]);if(Math.max(...xs)-Math.min(...xs)<row().width*.4||Math.max(...ys)-Math.min(...ys)<row().height*.4)return message('地标过于集中：横向和纵向各需覆盖至少 40% 的源图范围。');
 }return oldSave();};
 mode='add';$('addMode').classList.add('active');$('selectMode').classList.remove('active');
})();
