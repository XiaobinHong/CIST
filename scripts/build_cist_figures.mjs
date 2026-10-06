import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { spawnSync } from 'node:child_process';

// Native PowerPoint objects and a matching vector drawing share this geometry.
// Set the three CIST_* runtime variables documented in figures/README.md.
const moduleRoot = process.env.CIST_NODE_MODULES;
const skillDir = process.env.CIST_PRESENTATION_SKILL_DIR;
const python = process.env.CIST_RUNTIME_PYTHON;
if (![moduleRoot, skillDir, python].every(x => x && path.isAbsolute(x))) {
  throw new Error('Set absolute CIST_NODE_MODULES, CIST_PRESENTATION_SKILL_DIR, and CIST_RUNTIME_PYTHON');
}
process.env.RUNTIME_NODE_MODULES = moduleRoot;
const { Presentation, PresentationFile, FileBlob } = await import(pathToFileURL(path.join(moduleRoot, '@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const { resolvePresentationFont, finalizePresentation } = await import(pathToFileURL(path.join(skillDir, 'container_tools/artifact_tool_utils.mjs')).href);
const project = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const workspaceDir = path.join(project, 'figures');
const tmpDir = path.join(workspaceDir, '.build');
await fs.mkdir(tmpDir, { recursive: true });
const outputDir = path.join(workspaceDir, 'editable');
await fs.mkdir(outputDir, { recursive: true });
const finalPath = path.join(outputDir, process.env.CIST_FIGURE_PPTX_NAME || 'cist_figures.pptx');
const font = resolvePresentationFont({ fontFamily: 'Arial' });
const mathFont = resolvePresentationFont({ fontFamily: 'Cambria' });
const W = 1920, H = 1080;
const C = { ink:'#222222', gray:'#626A73', border:'#B7C0C6', faint:'#E8EDF0', text:'#0072B2', image:'#D55E00', green:'#009E73', low:'#56B4E9', mid:'#E69F00', high:'#CC79A7', paleGreen:'#F2F9F6', paleBlue:'#EDF6FB', paleOrange:'#FFF4ED', white:'#FFFFFF' };
const p = Presentation.create({ slideSize: {width:W,height:H} });
const pages = [];
let slide, prim, seq=0;
const esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
function addSlide(name) { slide=p.slides.add(); slide.background.fill=C.white; prim=[]; pages.push({name,slide,prim}); seq=0; }
function rect(x,y,w,h,fill=C.white,stroke=C.border,sw=1.8,name='rect',radius=0,dash=false) {
  const s=slide.shapes.add({geometry:'rect',name:`${name}-${++seq}`,position:{left:x,top:y,width:w,height:h},fill,line:{fill:stroke,width:sw,style:dash?'dashed':'solid'},...(radius?{borderRadius:radius}:{})});
  prim.push({kind:'rect',x,y,w,h,fill,stroke,sw,radius,dash}); return s;
}
function mathify(value) {
  const map={'E_(s|m)':'Eₛ|ₘ','E_i|t':'Eᵢ|ₜ','E_t|i':'Eₜ|ᵢ','Z*_t':'Zₜ*','Z*_i':'Zᵢ*','Z*_joint':'Z*joint','Z*_ref':'Z*ref','Z*_innov':'Z*innov','Γ_t':'Γₜ','Γ_i':'Γᵢ','Π_m':'Πₘ','p_0':'p₀','F_0':'F₀','F_1':'F₁','F_2':'F₂'};
  for(const [a,b]of Object.entries(map).sort((a,b)=>b[0].length-a[0].length))value=value.replaceAll(a,b);
  for(const [ascii,sub]of Object.entries({t:'ₜ',i:'ᵢ',m:'ₘ',s:'ₛ'}))for(const letter of ['H','X','W','p','q','w','R','Z'])value=value.replaceAll(`${letter}_${ascii}`,`${letter}${sub}`);
  return value;
}
function text(x,y,w,h,value,size=28,color=C.ink,bold=false,align='left',name='text',fontOverride=null) {
  value=mathify(value);
  const usedFont=fontOverride || (/[\u2080-\u209f\u1d62ΓΠλνβΔ†]/u.test(value)?mathFont:font);
  const s=slide.shapes.add({geometry:'textbox',name:`${name}-${++seq}`,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
  s.text=value;
  s.text.style={typeface:usedFont,fontSize:size,color,bold,alignment:align,verticalAlignment:'middle',wrap:'none',autoFit:'none',insets:{top:0,right:0,bottom:0,left:0}};
  prim.push({kind:'text',x,y,w,h,value,size,color,bold,align,font:usedFont}); return s;
}
function line(points,color=C.gray,sw=2.3,dash=false,arrow=false,name='line') {
  const xs=points.map(v=>v[0]),ys=points.map(v=>v[1]);
  const x=Math.min(...xs),y=Math.min(...ys),w=Math.max(0.1,Math.max(...xs)-x),h=Math.max(0.1,Math.max(...ys)-y);
  const commands=points.map(([px,py],i)=>({[i?'lineTo':'moveTo']:{x:px-x,y:py-y}}));
  const s=slide.shapes.add({geometry:'custom',name:`${name}-${++seq}`,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:color,width:sw,style:dash?'dashed':'solid'},customPaths:[{width:w,height:h,commands}]});
  prim.push({kind:'path',points,color,sw,dash});
  if(arrow){const a=points.at(-2),b=points.at(-1);const ang=Math.atan2(b[1]-a[1],b[0]-a[0]),r=10;poly([[b[0],b[1]],[b[0]-r*Math.cos(ang)-r*.5*Math.sin(ang),b[1]-r*Math.sin(ang)+r*.5*Math.cos(ang)],[b[0]-r*Math.cos(ang)+r*.5*Math.sin(ang),b[1]-r*Math.sin(ang)-r*.5*Math.cos(ang)]],color,color,0,`${name}-arrow`);}
  return s;
}
function poly(points,fill,stroke='none',sw=0,name='polygon') {
  const xs=points.map(v=>v[0]),ys=points.map(v=>v[1]),x=Math.min(...xs),y=Math.min(...ys),w=Math.max(.1,Math.max(...xs)-x),h=Math.max(.1,Math.max(...ys)-y);
  const commands=points.map(([px,py],i)=>({[i?'lineTo':'moveTo']:{x:px-x,y:py-y}}));commands.push({close:{}});
  const s=slide.shapes.add({geometry:'custom',name:`${name}-${++seq}`,position:{left:x,top:y,width:w,height:h},fill,line:{fill:stroke,width:sw},customPaths:[{width:w,height:h,commands}]});
  prim.push({kind:'poly',points,fill,stroke,sw});return s;
}
function ellipse(x,y,w,h,fill=C.white,stroke=C.ink,sw=2,name='ellipse') {
  const s=slide.shapes.add({geometry:'ellipse',name:`${name}-${++seq}`,position:{left:x,top:y,width:w,height:h},fill,line:{fill:stroke,width:sw}});
  prim.push({kind:'ellipse',x,y,w,h,fill,stroke,sw}); return s;
}
function op(x,y,w,h,label,color=C.gray,fill=C.white,size=27,name='operator') {rect(x,y,w,h,fill,color,2,name,7);return text(x+8,y+2,w-16,h-4,label,size,C.ink,false,'center',`${name}-label`);}
function mat(x,y,w,h,color,rows=5,cols=4,name='matrix',border=true) {
  if(border)rect(x,y,w,h,C.white,color,1.8,name);
  const pad=4,gap=3,cw=(w-pad*2-gap*(cols-1))/cols,ch=(h-pad*2-gap*(rows-1))/rows;
  for(let r=0;r<rows;r++)for(let c=0;c<cols;c++)rect(x+pad+c*(cw+gap),y+pad+r*(ch+gap),cw,ch,`${color}/${[20,40,65,85][(r*3+c)%4]}`,'none',0,`${name}-cell`);
}
function graph(x,y,w,h,name='graph',values=null) {
  const pts=[[.14,.38],[.35,.12],[.7,.2],[.88,.62],[.55,.84],[.14,.8],[.5,.46]].map(([a,b])=>[x+a*w,y+b*h]);
  const edges=[[0,1],[0,5],[0,6],[1,2],[1,6],[2,3],[2,6],[3,4],[4,5],[4,6],[5,6]];
  for(const [a,b]of edges)line([pts[a],pts[b]],C.border,2.4,false,false,`${name}-edge`);
  pts.forEach(([a,b],i)=>ellipse(a-10,b-10,20,20,values?values[i]:C.white,C.gray,2,`${name}-node`));
}
function bernsteinPlot(x,y,w,h,labels=true) {
  line([[x,y],[x,y+h],[x+w,y+h]],C.gray,1.6);
  [0,1,2].forEach(b=>{const points=[];for(let j=0;j<=60;j++){const t=j/60,v=b===0?(1-t)**2:b===1?2*t*(1-t):t*t;points.push([x+t*w,y+h-v*h]);}line(points,[C.low,C.mid,C.high][b],3.5);});
  if(labels){text(x-10,y+h+8,40,28,'0',22,C.gray);text(x+w-15,y+h+8,40,28,'2',22,C.gray);text(x+w*.44,y+h+8,70,28,'ν',24,C.ink,false,'center');}
}
function bands(x,y,w,h,name) {
  const colors=[C.low,C.mid,C.high];
  colors.forEach((col,b)=>{mat(x,y+b*(h+10),w,h,col,3,4,`${name}-band-${b}`);text(x+w+8,y+b*(h+10)+3,35,h-6,`b${b}`,22,C.gray);});
}
function gram(x,y,sz,name='gram') {
  const cw=sz/3;
  for(let r=0;r<3;r++)for(let c=0;c<3;c++)rect(x+c*cw,y+r*cw,cw-3,cw-3,r===c?`${C.green}/55`:`${C.green}/20`,C.white,1,`${name}-${r}${c}`);
  rect(x-1,y-1,sz+1,sz+1,'none',C.green,1.8,`${name}-border`);
}
function probability(x,y,w,h,name) {const vals=[.58,.25,.17];for(let c=0;c<3;c++)rect(x+c*(w/3+4),y+h*(1-vals[c]),w/3,h*vals[c],`${C.gray}/65`,'none',0,`${name}-bar`);line([[x-3,y+h+3],[x+w+14,y+h+3]],C.gray,1.2);}
function conditionalBranch(x,y,w,h,ref,aux) {
  rect(x,y,w,h,C.paleGreen,C.green,2.2,`conditional-${ref}`,9);
  text(x+16,y+9,w-32,34,`${ref==='t'?'Text':'Image'} reference  (${aux} | ${ref})`,27,C.ink,true);
  text(x+16,y+56,120,38,`H_${ref}, H_${aux}`,25,C.ink);
  op(x+145,y+53,156,46,'Q projection',C.green,C.white,24,`projection-${ref}`);
  line([[x+132,y+76],[x+143,y+76]],C.green,2.1,false,true);
  text(x+315,y+53,100,44,`E_${aux}|${ref}`,28,C.green,true);
  line([[x+302,y+76],[x+312,y+76]],C.green,2.1,false,true);
  text(x+16,y+114,188,42,`R_${ref} = Y − p_${ref}`,24,C.gray);
  op(x+145,y+164,156,46,'Joint solve',C.green,C.white,24,`solve-${ref}`);
  line([[x+183,y+154],[x+183,y+161]],C.green,2,false,true);
  gram(x+318,y+119,84,`full-gram-${ref}`);
  text(x+403,y+137,72,36,`Γ_${ref}`,26,C.green);
  line([[x+344,y+100],[x+344,y+113]],C.green,2,false,true);
  line([[x+316,y+187],[x+303,y+187]],C.green,2,false,true);
  text(x+312,y+211,152,40,`Z*_${ref}`,28,C.green,true,'center');
  line([[x+223,y+211],[x+223,y+231],[x+306,y+231]],C.green,2,false,true);
  text(x+19,y+h-41,278,33,'Reference fit + auxiliary innovation',21,C.gray);
}

// Figure 1. The diagram shows the scientific computation graph, not stage cards.
addSlide('cist_framework');
text(45,31,165,58,'CIST',40,C.ink,true);
text(205,32,1620,58,'Conditional innovation over multimodal graph spectra',34,C.ink);
text(55,113,200,42,'Common graph',27,C.ink,true);
graph(49,163,155,137,'common-graph');
text(90,304,100,36,'G = (V, E)',25,C.gray,false,'center');
op(236,195,66,54,'L',C.gray,C.white,31,'laplacian');
line([[205,231],[234,231]],C.gray,2.3,false,true);
text(334,111,370,40,'Overlapping spectral frame',27,C.ink,true);
bernsteinPlot(351,169,307,135);
text(332,345,403,43,'F_0 + F_1 + F_2 = I',26,C.ink,false,'center');
text(722,112,240,42,'Unimodal predictors',27,C.ink,true);
text(1001,112,522,42,'Conditional correction',27,C.green,true);
text(1591,112,260,42,'Joint prediction',27,C.ink,true);

const lanes=[{m:'t',y:452,label:'Text',color:C.text},{m:'i',y:762,label:'Image',color:C.image}];
for(const {m,y,label,color} of lanes){
  text(54,y-72,177,41,label,29,color,true);
  mat(58,y-16,112,96,color,5,4,`${m}-input`);text(76,y+88,88,33,`X_${m}`,27,color,false,'center');
  op(226,y+8,75,53,`W_${m}`,color,C.white,28,`${m}-learned-map`);
  line([[173,y+34],[223,y+34]],color,2.6,false,true);
  bands(351,y-69,103,48,`${m}-filtered`);
  line([[302,y+34],[325,y+34],[325,y+12],[347,y+12]],color,2.3,false,true);
  text(318,y+121,188,36,'F_b(L) X_m W_m',24,C.gray,false,'center');
  mat(573,y-62,103,173,C.gray,9,4,`${m}-concat`);
  [C.low,C.mid,C.high].forEach((co,b)=>rect(573,y-62+b*(173/3),8,173/3,co,'none',0,`${m}-band-strip`));
  line([[464,y+12],[569,y+12]],color,2.3,false,true);
  text(490,y-23,81,36,'Concat',24,C.gray,false,'center');
  text(581,y+121,88,34,`H_${m}`,29,color,true,'center');
  op(725,y+8,106,54,'MLP',color,C.white,27,`${m}-mlp`);
  line([[678,y+34],[721,y+34]],color,2.3,false,true);
  probability(871,y-10,64,67,`${m}-prediction`);text(869,y+76,83,33,`p_${m}`,28,color,true,'center');
  line([[833,y+34],[866,y+34]],color,2.3,false,true);
}
// The filter bank serves both modalities, with a shared W_m across its bands.
line([[511,307],[511,366],[330,366],[330,398],[347,398]],C.gray,2,false,true);
line([[330,399],[330,708],[347,708]],C.gray,2,false,true);

conditionalBranch(998,385,508,283,'t','i');
conditionalBranch(998,695,508,283,'i','t');
op(804,210,156,58,'Q metric',C.green,C.white,27,'Q-input');
line([[269,250],[269,350],[747,350],[747,283],[882,283],[882,270]],C.green,1.7,true,true,'L-to-Q');
line([[961,239],[983,239],[983,432],[1221,432],[1221,437]],C.green,1.9,true,true,'Q-to-text');
line([[983,432],[983,742],[1221,742],[1221,747]],C.green,1.9,true,true,'Q-to-image');
// Both complete spectral representations are inputs to each direction.
line([[680,421],[955,421],[955,459],[996,459]],C.text,2.2,false,true,'Ht-conditional');
line([[680,733],[971,733],[971,481],[996,481]],C.image,2.2,false,true,'Hi-conditional');
line([[955,459],[955,792],[996,792]],C.text,2.2,false,true,'Ht-swapped');
line([[971,733],[971,769],[996,769]],C.image,2.2,false,true,'Hi-swapped');
// Prediction is needed to form the residual only on fitting labels.
line([[937,503],[984,503],[984,525],[996,525]],C.gray,1.8,true,true,'pt-residual');
line([[937,813],[984,813],[984,835],[996,835]],C.gray,1.8,true,true,'pi-residual');

op(1595,449,235,103,'p_m + Z_m\nHalf-swap mean\nSimplex projection',C.gray,C.white,22,'qt-projection');
op(1595,759,235,103,'p_m + Z_m\nHalf-swap mean\nSimplex projection',C.gray,C.white,22,'qi-projection');
line([[1509,616],[1554,616],[1554,502],[1590,502]],C.green,2.3,false,true,'Zt-output');
line([[1509,926],[1554,926],[1554,812],[1590,812]],C.green,2.3,false,true,'Zi-output');
text(1672,571,108,39,'q_t',31,C.text,true,'center');
text(1672,881,108,39,'q_i',31,C.image,true,'center');
line([[942,475],[987,475],[987,371],[1573,371],[1573,473],[1591,473]],C.gray,1.7,true,true,'pt-projection');
line([[942,785],[987,785],[987,681],[1573,681],[1573,783],[1591,783]],C.gray,1.7,true,true,'pi-projection');
// Final calibrated weights couple directions rather than independently scoring bands.
op(1569,202,285,93,'OOF convex blend',C.green,C.paleGreen,29,'oof-blend');
text(1546,154,335,38,'w ≥ 0,  w_t + w_i ≤ 1 − ρ',23,C.gray,false,'center');
op(1577,327,110,52,'p_0',C.gray,C.white,29,'unimodal-base-mean');
line([[1632,326],[1632,298]],C.gray,2.1,false,true,'p0-to-blend');
line([[1716,449],[1716,354],[1739,354],[1739,298]],C.text,2.3,false,true,'qt-blend');
line([[1833,810],[1874,810],[1874,246],[1856,246]],C.image,2.3,false,true,'qi-blend');
text(1558,978,326,75,'p = (1 − w_t − w_i)p_0\n+ w_t q_t + w_i q_i',24,C.ink,false,'center');
// Graph enters the residual metric as well as the polynomial filters.
rect(51,981,1409,67,C.white,C.border,1.4,'graph-metric-strip',0);
text(71,994,885,37,'Graph geometry:  Q = M / n + (βL + λI) / N,  λ > 0',27,C.green);
text(1000,994,445,37,'M uses residual-fit labels only',24,C.gray);
line([[269,249],[269,367],[194,367],[194,979]],C.gray,1.6,true,false,'L-metric');
text(1157,286,161,39,'E_(s|m) = (I − Π_m',26,C.green);
text(1312,283,23,21,'Q',18,C.green,false,'left','metric-superscript',mathFont);
text(1330,286,102,39,') H_s',26,C.green);
text(1079,325,389,35,'Full Gram retains cross-band overlap',24,C.gray,false,'center');
text(700,905,260,42,'Same graph, two modalities',23,C.gray,false,'center');
slide.speakerNotes.textFrame.setText('CIST method specification: normalized Laplacian, shared learned per-modality map, three overlapping quadratic Bernstein windows, two symmetric reference/auxiliary directions, Q-orthogonal conditional innovation, function-space regularization, full coupled Gram and pseudoinverse. Each direction averages its predictions and corrections over two exchanged inner halves before simplex projection. OOF predictions fit nonnegative weights w_t and w_i with sum at most 1-rho. M contains only residual-fitting labels. Validation selects configurations; test labels are excluded. Figure uses native PowerPoint shapes, text, paths, and lines. Reference graphical grammar: SSR, NeurIPS 2025, Figure 1 (frequency curves and explicit multimodal spectral tensors), https://proceedings.neurips.cc/paper_files/paper/2025/file/288c9c3c9d214dd61282f885dfbc6117-Paper-Conference.pdf . SPE, ICLR 2024, Figure 1 (explicit matrices and operator placement), https://arxiv.org/abs/2310.02579 . Their layouts, labels, palettes, and artwork are not reproduced.');

// Figure 2. Schematic motivation from algebra; no fabricated empirical values.
addSlide('cist_motivation');
text(45,34,1808,61,'Frequency, conditional task value, and correction overlap',36,C.ink,true);
const xA=56,xB=693,xC=1328,colW=535;
text(xA,133,colW,45,'(a) Graph frequency',30,C.ink,true);
text(xB,133,colW,45,'(b) Conditional task value',30,C.ink,true);
text(xC,133,colW,45,'(c) Joint correction',30,C.ink,true);
line([[637,130],[637,996]],C.faint,2);
line([[1273,130],[1273,996]],C.faint,2);
bernsteinPlot(xA+57,225,390,203);
text(xA+72,181,421,37,'Exact Bernstein window responses',25,C.gray);
[[C.low,'Low'],[C.mid,'Mid'],[C.high,'High']].forEach(([co,l],i)=>{line([[xA+70+i*145,483],[xA+103+i*145,483]],co,4);text(xA+112+i*145,465,105,38,l,26,C.ink);});
text(xA+10,531,colW-15,67,'Each frequency band can contain\nshared or modality-specific signals',26,C.ink);
graph(xA+40,637,192,147,'smooth-signal',[C.low,C.low,C.low,C.low,C.low,C.low,C.low]);
graph(xA+307,637,192,147,'varying-signal',[C.high,C.white,C.high,C.white,C.high,C.white,C.high]);
text(xA+15,797,244,39,'Smooth variation',26,C.gray,false,'center');
text(xA+283,797,244,39,'Rapid variation',26,C.gray,false,'center');
text(xA+17,883,colW-27,66,'Frequency describes variation on G.\nTask residuals determine its use.',26,C.ink);

// Simple orthogonal geometry shows why different features can have zero value.
const o=[xB+132,449],u=[xB+430,449],v=[xB+306,271];
poly([[o[0]-20,o[1]+24],[u[0]+20,u[1]+24],[u[0]+45,u[1]-26],[o[0]+5,o[1]-26]],C.paleBlue,'none',0,'reference-space');
line([o,u],C.text,3.5,false,true,'reference-vector');
line([o,v],C.image,3.5,false,true,'auxiliary-vector');
line([[v[0],o[1]],v],C.green,3,false,true,'innovation-vector');
line([[v[0],o[1]],[v[0],v[1]]],C.green,2,true,false);
text(xB+296,457,215,39,'col(H_t)',27,C.text);
text(xB+315,230,174,43,'H_i',28,C.image,true);
text(xB+323,339,125,40,'E_i|t',27,C.green,true);
text(xB+17,522,colW-23,64,'Remove the reference subspace\nbefore estimating auxiliary value',26,C.ink);
rect(xB+9,623,colW-17,101,C.white,C.border,1.5,'zero-value-case');
text(xB+25,635,colW-50,36,'Different feature, zero task value',27,C.ink,true);
text(xB+25,678,colW-50,34,'E ≠ 0,  Eᵀ M R = 0  implies  ΔJ = 0',25,C.gray);
rect(xB+9,751,colW-17,108,C.paleGreen,C.green,1.7,'positive-value-case');
text(xB+25,762,colW-50,36,'Residual alignment creates value',27,C.ink,true);
text(xB+25,806,colW-50,35,'ΔJ = ½ ‖Z*_joint − Z*_ref‖²_Q',26,C.green);
text(xB+15,900,colW-23,68,'Value is conditional on a predictor\nand on the graph-aware fit metric.',26,C.ink);

// Overlapping bands do not imply orthogonal conditional residual directions.
gram(xC+134,240,252,'coupled-Gram');
text(xC+193,195,162,37,'Γ = EᵀQE',30,C.green,true,'center');
['0','1','2'].forEach((l,i)=>{text(xC+93,240+i*84,38,80,l,25,C.gray,false,'center');text(xC+136+i*84,499,80,38,l,25,C.gray,false,'center');});
text(xC+47,551,colW-68,65,'Overlapping windows and sparse labels\nproduce cross-band terms',26,C.ink);
text(xC+18,643,colW-31,73,'A* = Γ† Eᵀ M R / n\nZ*_innov = E A*',29,C.green,false,'center');
line([[xC+110,802],[xC+423,802]],C.gray,2);
line([[xC+146,802],[xC+371,731]],C.mid,3.4,false,true,'correction-band1');
line([[xC+146,802],[xC+371,756]],C.high,3.4,false,true,'correction-band2');
text(xC+32,831,colW-48,39,'Two bands may explain the same residual',24,C.gray,false,'center');
text(xC+17,888,colW-31,70,'A joint solve accounts for overlap.\nA duplicate subspace adds zero gain.',26,C.ink);
text(51,1014,1800,35,'Conceptual schematic. Curves follow the filter definitions; geometry illustrates the quadratic objective, not dataset measurements.',22,C.gray);
slide.speakerNotes.textFrame.setText('Motivation is a conceptual schematic, not an empirical figure. Panel a uses exact responses F0=(1-nu/2)^2, F1=2(nu/2)(1-nu/2), F2=(nu/2)^2; nu denotes a spectral eigenvalue, while lambda denotes function-space ridge regularization. Frequency describes graph variation without imposing shared/private semantics. Panel b illustrates Q-orthogonal residualization and the condition E^T M R=0 for zero auxiliary task gain. Panel c depicts the structural full Gram E^T Q E, not measured correlation strengths. Off-diagonal blocks indicate possible coupling from overlapping frame windows and nonuniform label masks. A*=Gamma pseudoinverse E^T M R/n. The function-space nested projection identity gives Delta J=1/2||Z*_joint-Z*_reference||_Q^2. Duplicate auxiliary spans give zero gain. No empirical counts, performance metrics, or dataset values are invented.');

function svg(page){
  let s=`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><rect width="100%" height="100%" fill="#fff"/>`;
  const clr=(c)=>{if(c==='none')return 'none';if(c.includes('/')){const [h,a]=c.split('/');return h;}return c;};
  const opacity=(c)=>c?.includes('/')?Number(c.split('/')[1])/100:1;
  for(const a of page.prim){
    if(a.kind==='rect')s+=`<rect x="${a.x}" y="${a.y}" width="${a.w}" height="${a.h}" rx="${a.radius||0}" fill="${clr(a.fill)}" fill-opacity="${opacity(a.fill)}" stroke="${clr(a.stroke)}" stroke-width="${a.sw}" ${a.dash?'stroke-dasharray="8 6"':''}/>`;
    if(a.kind==='ellipse')s+=`<ellipse cx="${a.x+a.w/2}" cy="${a.y+a.h/2}" rx="${a.w/2}" ry="${a.h/2}" fill="${clr(a.fill)}" stroke="${clr(a.stroke)}" stroke-width="${a.sw}"/>`;
    if(a.kind==='path')s+=`<polyline points="${a.points.map(v=>v.join(',')).join(' ')}" fill="none" stroke="${a.color}" stroke-width="${a.sw}" ${a.dash?'stroke-dasharray="8 6"':''}/>`;
    if(a.kind==='poly')s+=`<polygon points="${a.points.map(v=>v.join(',')).join(' ')}" fill="${clr(a.fill)}" stroke="${clr(a.stroke)}" stroke-width="${a.sw}"/>`;
    if(a.kind==='text'){
      const ls=a.value.split('\n'),lh=a.size*1.19,base=a.y+(a.h-lh*ls.length)/2+a.size*.96;
      const anchor=a.align==='center'?'middle':a.align==='right'?'end':'start',x=a.align==='center'?a.x+a.w/2:a.align==='right'?a.x+a.w:a.x;
      s+=`<text x="${x}" y="${base}" font-family="${esc(a.font)}" font-size="${a.size}" font-weight="${a.bold?'700':'400'}" fill="${a.color}" text-anchor="${anchor}">`;
      ls.forEach((l,i)=>s+=`<tspan x="${x}" dy="${i?lh:0}">${esc(l)}</tspan>`);s+='</text>';
    }
  }return s+'</svg>';
}
for(const pg of pages){await fs.writeFile(path.join(workspaceDir,`${pg.name}.svg`),svg(pg));await fs.writeFile(path.join(tmpDir,`${pg.name}.primitives.json`),JSON.stringify({W,H,primitives:pg.prim}));}

const candidate=path.join(tmpDir,'candidate.pptx');
await (await PresentationFile.exportPptx(p)).save(candidate);
const receipt=await finalizePresentation({workspaceDir,candidatePath:candidate,finalPath,pythonExecutable:python,integrityValidatorPath:path.join(skillDir,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skillDir,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu',`${W*9525},${H*9525}`,'--validate-heading-fit'],explicitTotalSlideCount:2,requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[],fontPolicy:{basis:'design',families:[font,mathFont]},verifyArtifactToolImport:true,receiptPath:path.join(tmpDir,`${path.basename(finalPath)}.validation.json`)});
await fs.copyFile(finalPath, path.join(workspaceDir,'cist_figures.pptx'));
// Render the final file (after round-trip), not an unvalidated internal preview.
const finalDeck=await PresentationFile.importPptx(await FileBlob.load(finalPath));
for(let i=0;i<pages.length;i++){
  const sl=finalDeck.slides.getItem(i);const png=await finalDeck.export({slide:sl,format:'png',scale:1});
  await fs.writeFile(path.join(workspaceDir,`${pages[i].name}.png`),new Uint8Array(await png.arrayBuffer()));
  const layout=await sl.export({format:'layout'});await fs.writeFile(path.join(tmpDir,`${pages[i].name}.layout.json`),await layout.text());
}

// Vector PDFs use the same shape map. Arial TrueType is embedded when available.
const pdfScript=String.raw`import json,sys,os
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
fontdir=os.path.join(os.environ.get('WINDIR',''),'Fonts')
regular=os.path.join(fontdir,'arial.ttf'); bold=os.path.join(fontdir,'arialbd.ttf')
if not (os.path.isfile(regular) and os.path.isfile(bold)): raise RuntimeError('Arial TTF is required for matching vector PDFs')
pdfmetrics.registerFont(TTFont('CISTArial',regular)); pdfmetrics.registerFont(TTFont('CISTArialBold',bold))
pdfmetrics.registerFont(TTFont('CISTCambria',os.path.join(fontdir,'cambria.ttc'))); pdfmetrics.registerFont(TTFont('CISTCambriaBold',os.path.join(fontdir,'cambriab.ttf')))
def color(c):
 if c=='none': return None
 parts=c.split('/'); h=parts[0].lstrip('#'); return tuple(int(h[i:i+2],16)/255 for i in (0,2,4))+(float(parts[1])/100 if len(parts)>1 else 1,)
for item in sys.argv[1:]:
 d=json.load(open(item,encoding='utf-8')); W,H=d['W'],d['H']; out=os.path.join(os.path.dirname(os.path.dirname(item)),os.path.basename(item).replace('.primitives.json','.pdf')); c=canvas.Canvas(out,pagesize=(W,H))
 for a in d['primitives']:
  c.saveState();kind=a['kind']; fill=color(a.get('fill','none')); stroke=color(a.get('stroke',a.get('color','none')))
  if fill:c.setFillColorRGB(*fill[:3]);c.setFillAlpha(fill[3])
  if stroke:c.setStrokeColorRGB(*stroke[:3]);c.setStrokeAlpha(stroke[3])
  c.setLineWidth(a.get('sw',0));c.setDash([8,6] if a.get('dash') else [])
  if kind=='rect':c.roundRect(a['x'],H-a['y']-a['h'],a['w'],a['h'],a.get('radius',0),stroke=int(bool(stroke)),fill=int(bool(fill)))
  elif kind=='ellipse':c.ellipse(a['x'],H-a['y']-a['h'],a['x']+a['w'],H-a['y'],stroke=int(bool(stroke)),fill=int(bool(fill)))
  elif kind in ['path','poly']:
   pa=c.beginPath();points=a['points'];pa.moveTo(points[0][0],H-points[0][1])
   for x,y in points[1:]:pa.lineTo(x,H-y)
   if kind=='poly':pa.close()
   c.drawPath(pa,stroke=int(bool(stroke)),fill=int(bool(fill)))
  elif kind=='text':
   co=color(a['color']);c.setFillColorRGB(*co[:3]);f=('CISTCambria' if a['font']=='Cambria' else 'CISTArial')+('Bold' if a['bold'] else '');c.setFont(f,a['size']);ls=a['value'].split('\n');lh=a['size']*1.19;base=a['y']+(a['h']-lh*len(ls))/2+a['size']*.96
   for i,l in enumerate(ls):
    x=a['x']; y=H-base-i*lh
    if a['align']=='center':c.drawCentredString(x+a['w']/2,y,l)
    elif a['align']=='right':c.drawRightString(x+a['w'],y,l)
    else:c.drawString(x,y,l)
  c.restoreState()
 c.showPage();c.save();print(out)
`;
await fs.writeFile(path.join(tmpDir,'vector_pdf.py'),pdfScript);
const pdfRun=spawnSync(python,[path.join(tmpDir,'vector_pdf.py'),...pages.map(pg=>path.join(tmpDir,`${pg.name}.primitives.json`))],{encoding:'utf8'});
if(pdfRun.status!==0)throw new Error(pdfRun.stderr||'Vector PDF conversion failed');
console.log(pdfRun.stdout);console.log(JSON.stringify({pptx:finalPath,slides:pages.length,receipt},null,2));
