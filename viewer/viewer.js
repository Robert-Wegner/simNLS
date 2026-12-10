import {vertex,screenShader} from './shaders.js';
const $=id=>document.getElementById(id), canvas=$('canvas');
const gl=canvas.getContext('webgl2',{alpha:false,antialias:false,preserveDrawingBuffer:false});
function status(s,bad=false){$('status').textContent=s;$('status').classList.toggle('error',bad)}
if(!gl){status('WebGL2 is unavailable. Enable browser hardware acceleration.',true);throw Error('WebGL2 required')}
function program(fs){const p=gl.createProgram();for(const [type,src] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fs]]){const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));gl.attachShader(p,s);gl.deleteShader(s)}gl.linkProgram(p);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p));return p}
let screenProgram;try{screenProgram=program(screenShader)}catch(e){status('Shader error: '+e.message,true);throw e}
const vao=gl.createVertexArray();gl.bindVertexArray(vao);const uni=new Map();function u(p,name){let m=uni.get(p);if(!m){m=new Map();uni.set(p,m)}if(!m.has(name))m.set(name,gl.getUniformLocation(p,name));return m.get(name)}
const i=(p,n,v)=>gl.uniform1i(u(p,n),v), f=(p,n,v)=>gl.uniform1f(u(p,n),v), v2=(p,n,x,y)=>gl.uniform2f(u(p,n),x,y), v3=(p,n,v)=>gl.uniform3fv(u(p,n),v),v4=(p,n,v)=>gl.uniform4fv(u(p,n),v);
let colorTex=null,textureN=0,run=null,runs=[],frameIndex=0,desiredIndex=0,data=null,frame=null,selected=null,zoom=1,center=[.5,.5],direction=0,loading=false,generation=0,cache=new Map(),pending=new Map(),lastTime=0,timer=null;
function makeTextures(N){
  if(textureN===N)return;
  if(N>gl.getParameter(gl.MAX_TEXTURE_SIZE))throw Error('Grid exceeds WebGL2 texture limits');
  if(colorTex)gl.deleteTexture(colorTex);
  colorTex=gl.createTexture();gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,colorTex);
  gl.texStorage2D(gl.TEXTURE_2D,1,gl.RGBA8,N,N);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);textureN=N;
}
function currentMode(){return run?.modes.find(m=>m.id===$('mode').value)}
function viewQuery(){return new URLSearchParams({mode:$('mode').value,exposure:10**Number($('exposure').value),tone:$('tone').value,sensitivity:$('sensitivity').value,visibility:Math.max(0,Number($('visibility').value)||0),gene:$('gene').value||0,component:$('component').value||0})}
function uploadRGB(arr){
  const rgba=new Uint8Array(run.grid*run.grid*4);for(let j=0,k=0;j<arr.length;j+=3,k+=4){rgba[k]=arr[j];rgba[k+1]=arr[j+1];rgba[k+2]=arr[j+2];rgba[k+3]=255}
  gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,colorTex);gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,run.grid,run.grid,gl.RGBA,gl.UNSIGNED_BYTE,rgba);draw();
}
function draw(){const dpr=Math.min(devicePixelRatio||1,2),w=Math.max(1,Math.round(canvas.clientWidth*dpr)),h=Math.max(1,Math.round(canvas.clientHeight*dpr));if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,w,h);if(!data){gl.clearColor(.027,.035,.047,1);gl.clear(gl.COLOR_BUFFER_BIT);return}const P=screenProgram;gl.useProgram(P);gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,colorTex);let filter=$('smooth').checked?gl.LINEAR:gl.NEAREST;gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,filter);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,filter);i(P,'image',0);v2(P,'viewport',w,h);v2(P,'center',...center);f(P,'zoom',zoom);i(P,'N',run.grid);i(P,'showSelected',selected?1:0);gl.uniform2i(u(P,'selected'),...(selected||[0,0]));gl.drawArrays(gl.TRIANGLES,0,3);$('zoomText').textContent=zoom.toFixed(2)+'×'}
new ResizeObserver(draw).observe($('viewport'));
async function fetchFrame(k,g=generation){
  if(g!==generation||!run||k<0||k>=run.frames.length)return null;
  if(cache.has(k)){const v=cache.get(k);cache.delete(k);cache.set(k,v);return v}
  if(pending.has(k))return pending.get(k);
  const record=run.frames[k],N=run.grid,q=viewQuery();q.set('id',record.id);
  const task=(async()=>{const r=await fetch('/api/visualization?'+q);if(!r.ok)throw Error('Visualization request failed: '+r.status);const buf=await r.arrayBuffer();if(g!==generation)return null;if(buf.byteLength!==3*N*N)throw Error('RGB frame byte size mismatch');const arr=new Uint8Array(buf);cache.set(k,arr);const cap=Math.max(1,Math.min(8,Math.floor(96*1024**2/arr.byteLength)));while(cache.size>cap)cache.delete(cache.keys().next().value);return arr})();
  pending.set(k,task);try{return await task}finally{if(g===generation)pending.delete(k)}
}
function pause(){direction=0;clearTimeout(timer);timer=null;$('play').textContent='Play ▶';$('reverse').textContent='◀ Play';$('play').classList.remove('active');$('reverse').classList.remove('active')}
function start(dir){if(direction===dir){pause();return}pause();if(!run)return;direction=dir;$(dir===1?'play':'reverse').classList.add('active');$(dir===1?'play':'reverse').textContent='Pause ❚❚';lastTime=performance.now();schedule()}
function schedule(){clearTimeout(timer);if(!direction)return;timer=setTimeout(tick,Math.max(0,1000/Math.max(1,Math.min(60,Number($('fps').value)||12))-(performance.now()-lastTime)))}
async function tick(){if(!direction)return;if(loading||controlTimer!==null){timer=setTimeout(tick,20);return}let k=frameIndex+direction;if(k<0||k>=run.frames.length){if(!$('loop').checked){pause();return}k=k<0?run.frames.length-1:0}lastTime=performance.now();await seek(k,false);schedule()}
async function seek(k,manual=true){
  if(!run||!run.frames.length)return;if(manual)pause();k=Math.max(0,Math.min(run.frames.length-1,Math.round(k)));desiredIndex=k;$('timeline').value=k;if(loading)return;loading=true;const g=generation;
  try{while(g===generation){const target=desiredIndex;const arr=await fetchFrame(target,g);if(g!==generation||!arr)return;if(desiredIndex!==target)continue;makeTextures(run.grid);data=arr;frame=run.frames[target];frameIndex=target;uploadRGB(arr);updateFrame();if($('status').textContent!=='Ready')status('Ready');fetchFrame(target+(direction||1),g).catch(()=>{});break}}
  catch(e){if(g===generation){pause();status(e.message,true)}}finally{if(g===generation)loading=false}
}
function metricBox(el,rows){el.replaceChildren();for(const [k,v] of rows){const a=document.createElement('span'),b=document.createElement('strong');a.textContent=k;b.textContent=v;el.append(a,b)}}
const fmt=v=>typeof v==='number'&&Number.isFinite(v)?(Math.abs(v)>=.001&&Math.abs(v)<10000?v.toFixed(5):v.toExponential(3)):'—';
function updateFrame(){$('time').textContent=`t = ${frame.time.toFixed(5)}`;$('frameInfo').textContent=`Frame ${frameIndex+1}/${run.frames.length} · step ${frame.step} · block ${frame.block}`;$('timeline').value=frameIndex;metricBox($('diagnostics'),[['Grid',`${run.grid}²`],['Domain length',run.length],['Mass 1',fmt(frame.mass[0])],['Mass 2',fmt(frame.mass[1])],['Mass 3',fmt(frame.mass[2])],['Total mass',fmt(frame.total_mass)],['Relative mass drift',fmt(frame.relative_mass_drift)],['Run wall time',fmt(frame.wall_seconds)+' s']]);inspect()}
function resetView(){zoom=1;center=[.5,.5];draw()}
function populateModes(){
  const previous=$('mode').value; $('mode').replaceChildren();$('gene').replaceChildren();$('component').replaceChildren();
  if(!run)return;
  const groups=new Map();for(const m of run.modes){if(!groups.has(m.category)){const g=document.createElement('optgroup');g.label=m.category;groups.set(m.category,g);$('mode').append(g)}const o=new Option(m.label+(m.available?(m.baked?' [fixed RGB]':''):' [unavailable]'),m.id);o.disabled=!m.available;groups.get(m.category).append(o)}
  run.geneNames.forEach((v,i)=>$('gene').append(new Option(v,i)));for(let i=0;i<=run.geneNames.length;i++)$('component').append(new Option(`Z${i}`,i));
  $('mode').value=run.modes.some(m=>m.id===previous&&m.available)?previous:(run.modes.find(m=>m.available)?.id||'');
}
let controlTimer=null;
function chooseRun(index,step=null){
  pause();clearTimeout(controlTimer);controlTimer=null;generation++;loading=false;cache=new Map();pending=new Map();data=null;frame=null;run=runs[index]||null;selected=null;populateModes();modeUI();resetView();$('timeline').max=Math.max(0,(run?.frames.length||1)-1);$('settings').textContent=run?JSON.stringify(run.settings,null,2):'—';$('time').textContent='t = —';$('frameInfo').textContent='No frame';metricBox($('diagnostics'),[]);inspect();
  $('storedData').textContent=run?run.stored.join(', '):'—';if(run){let k=step===null?0:run.frames.findIndex(f=>f.step===step);seek(Math.max(0,k))}
}
async function rescan(){pause();$('refresh').disabled=true;try{const old=run?.run_id,step=frame?.step;const r=await fetch('/api/catalog');if(!r.ok)throw Error('Catalog request failed');const c=await r.json();runs=c.runs;$('run').replaceChildren();runs.forEach((v,i)=>$('run').append(new Option(`${v.run_id} · ${v.settings.architecture.toUpperCase()} · ${v.grid}² · ${v.frames.length} frames`,i)));$('catalogInfo').textContent=`${runs.length} run(s) · ${runs.reduce((a,r)=>a+r.frames.length,0)} frames`;$('warnings').textContent=c.warnings.join('\n')||'None';let ix=Math.max(0,runs.findIndex(v=>v.run_id===old));$('run').value=ix;chooseRun(ix,step);if(!runs.length)status('No simulation blocks found. Put ZIPs or extracted folders into data/ and rescan.',true)}catch(e){status(e.message,true)}finally{$('refresh').disabled=false}}
function modeUI(){
  const m=currentMode(),kind=m?.renderer;const fixed=!!m?.baked;
  $('mode').disabled=!m;$('geneRow').hidden=m?.selector!=='gene';$('componentRow').hidden=m?.selector!=='component';
  $('exposure').disabled=!m||fixed||['gray','grayMasked','rgbFloat','genomeRGB','hiddenRGB'].includes(kind);
  $('tone').disabled=!m||fixed||!['density','densityRGB'].includes(kind);
  $('sensitivity').disabled=!m||fixed||kind!=='genomeRGB';
  $('visibility').disabled=!m||fixed||!['genomeRGB','geneRGB','signedMasked','grayMasked'].includes(kind);
  $('exposureValue').value=kind==='hiddenRGB'?'—':fixed?(kind==='genomeRGB'?'—':'3.00'):(10**Number($('exposure').value)).toFixed(2);$('sensitivityValue').value=fixed&&kind==='genomeRGB'?'6.0':Number($('sensitivity').value).toFixed(1);
  const l=$('legend');if(!m){l.textContent='Select a run.';return}
  if(kind==='hiddenRGB'){l.textContent=(fixed?'Recorded RGB · ':'')+'R = h1 · G = h2 · B = h3 · −1 black, 0 mid-gray, +1 full channel';return}
  if(m.id==='conversionRGB'){l.textContent=(fixed?'Recorded RGB · ':'')+'R = C12 · G = C13 · B = C23 · 0 black, 1 full channel';return}
  if(fixed){l.textContent=kind==='densityRGB'?'Recorded density RGB · fixed exponential exposure 3':kind==='genomeRGB'?'Recorded genome projection · fixed sensitivity 6, visibility 0.08':kind==='geneRGB'?'Recorded gene RGB · fixed exposure 3, visibility 0.08':'Recorded RGB · fixed rendering settings';return}
  if(['densityRGB','currentRGB','couplingRGB','rgbFloat'].includes(kind)){const names=kind==='couplingRGB'?['G12','G13','G23']:['Fluid 1','Genome','Fluid 3'];l.replaceChildren(...names.flatMap((s,k)=>{let b=document.createElement('span');b.className='swatch';b.style.background=['#f44','#4d4','#48f'][k];return [b,document.createTextNode(s)]}))}
  else if(kind==='signed'||kind==='signedMasked')l.innerHTML='<span class="swatch" style="background:#2ebaff"></span>Negative <span class="swatch" style="background:#595959"></span>Zero <span class="swatch" style="background:#ff7830"></span>Positive';
  else if(kind==='phase'||kind==='current')l.textContent='Hue = phase/direction · brightness = amplitude/current magnitude';
  else if(kind==='genomeRGB')l.textContent='Genome projection (not a unique identifier)';
  else if(kind==='gray'||kind==='grayMasked')l.textContent='Black = 0 · white = 1 (gray where neighbor overlap is undefined)';
  else if(kind==='variation')l.textContent='Genome variation · periodic nearest neighbors · density validity threshold 0.08';
  else l.textContent='Brightness represents magnitude.';
}
function changeMode(){
  modeUI();if(!run)return;clearTimeout(controlTimer);generation++;loading=false;cache=new Map();pending=new Map();
  // Avoid a request for every intermediate slider position. Keep the old image
  // visible until the new one arrives, without a flashing loading message.
  controlTimer=setTimeout(()=>{controlTimer=null;if(run)seek(desiredIndex,false)},75);
}
function uv(ev){const b=canvas.getBoundingClientRect(),s=Math.min(b.width,b.height)*zoom;return [center[0]+(ev.clientX-b.left-b.width/2)/s,center[1]-(ev.clientY-b.top-b.height/2)/s]}
function zoomAt(factor,ev){const old=ev?uv(ev):center.slice();zoom=Math.max(.25,Math.min(128,zoom*factor));if(ev){const now=uv(ev);center[0]+=old[0]-now[0];center[1]+=old[1]-now[1]}draw()}
let drag=null;canvas.addEventListener('pointerdown',e=>{canvas.focus();canvas.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,c:center.slice(),moved:false}});canvas.addEventListener('pointermove',e=>{if(drag){const b=canvas.getBoundingClientRect(),s=Math.min(b.width,b.height)*zoom,dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.hypot(dx,dy)>3)drag.moved=true;if(drag.moved){center=[drag.c[0]-dx/s,drag.c[1]+dy/s];draw()}}const p=uv(e);$('coords').textContent=run&&p.every(v=>v>=0&&v<1)?`x ${(p[0]*run.length).toFixed(3)} · y ${(p[1]*run.length).toFixed(3)}`:'x — · y —'});canvas.addEventListener('pointerup',e=>{if(drag&&!drag.moved&&run&&data){let p=uv(e);if(p.every(v=>v>=0&&v<1)){selected=p.map(v=>Math.floor(v*run.grid));inspect();draw()}}drag=null});canvas.addEventListener('pointercancel',()=>drag=null);canvas.addEventListener('wheel',e=>{e.preventDefault();zoomAt(Math.exp(-e.deltaY*.0015),e)},{passive:false});canvas.addEventListener('dblclick',e=>zoomAt(2,e));
let inspectSerial=0;
async function inspect(){
  const serial=++inspectSerial;
  if(!selected||!data||!run||!frame){$('inspector').textContent='Click a point in the viewport.';$('genes').replaceChildren();$('complex').textContent='—';return}
  const [x,y]=selected,N=run.grid,q=viewQuery();q.set('id',frame.id);q.set('x',x);q.set('y',y);const g=generation;
  try{const r=await fetch('/api/point?'+q);if(!r.ok)throw Error('Inspector request failed');const d=await r.json();if(serial!==inspectSerial||g!==generation)return;
    const rows=[['Grid coordinate',`${x}, ${y}`],['Physical x, y',`${fmt(x*run.length/N)}, ${fmt(y*run.length/N)}`]];
    for(const [k,v] of Object.entries(d.values))rows.push([k,v.map(fmt).join(', ')]);
    if(!d.genes&&!d.complex)rows.push(['Raw genes / fields','Not recorded or derivable']);metricBox($('inspector'),rows);
    $('genes').replaceChildren(...(d.genes||[]).map((v,k)=>{const a=document.createElement('span');a.textContent=run.geneNames[k]+' '+fmt(v);return a}));
    $('complex').textContent=d.complex?d.complex.map((v,k)=>`${run.fields[k].padEnd(4)} ${fmt(v[0])} ${v[1]>=0?'+':'−'} ${fmt(Math.abs(v[1]))}i`).join('\n'):'Not recorded';
  }catch(e){if(serial===inspectSerial&&g===generation)$('inspector').textContent=e.message}
}
$('refresh').onclick=rescan;$('run').onchange=()=>chooseRun(Number($('run').value));$('first').onclick=()=>seek(0);$('last').onclick=()=>seek(run?.frames.length-1);$('prev').onclick=()=>seek(desiredIndex-1);$('next').onclick=()=>seek(desiredIndex+1);$('play').onclick=()=>start(1);$('reverse').onclick=()=>start(-1);$('timeline').oninput=e=>seek(Number(e.target.value));$('seek').onclick=()=>{if(!run||$('goto').value==='')return;let t=Number($('goto').value),k=0;for(let j=1;j<run.frames.length;j++)if(Math.abs(run.frames[j].time-t)<Math.abs(run.frames[k].time-t))k=j;seek(k)};$('goto').onkeydown=e=>{if(e.key==='Enter')$('seek').click()};for(const id of ['mode','gene','component','tone','exposure','sensitivity','visibility'])$(id).addEventListener('input',changeMode);$('smooth').onchange=draw;$('resetView').onclick=resetView;$('zoomIn').onclick=()=>zoomAt(1.5);$('zoomOut').onclick=()=>zoomAt(1/1.5);$('height').oninput=e=>$('viewport').style.height=e.target.value+'px';$('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('viewport').requestFullscreen();document.addEventListener('keydown',e=>{if(['INPUT','SELECT','TEXTAREA','BUTTON'].includes(e.target.tagName)||e.ctrlKey||e.metaKey||e.altKey)return;if(e.code==='Space'){e.preventDefault();direction?pause():start(1)}else if(e.key==='ArrowLeft'){e.preventDefault();seek(desiredIndex-1)}else if(e.key==='ArrowRight'){e.preventDefault();seek(desiredIndex+1)}else if(e.key==='Home'){e.preventDefault();seek(0)}else if(e.key==='End'){e.preventDefault();seek(run?.frames.length-1)}});canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();pause();status('GPU context lost. Reload the page to restore it.',true)});modeUI();rescan();
