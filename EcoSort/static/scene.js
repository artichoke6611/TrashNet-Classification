import * as T from './three.js'
import {RoundedBoxGeometry} from './box.js'
const canvas=document.querySelector('canvas'),tip=document.querySelector('#tip')
const renderer=new T.WebGLRenderer({canvas,alpha:true,antialias:true})
renderer.shadowMap.enabled=true
renderer.shadowMap.type=T.PCFSoftShadowMap
const scene=new T.Scene(),cam=new T.OrthographicCamera(-8,8,4,-4,.1,100)
cam.position.set(0,8,25);cam.lookAt(0,0,0)
cam.position.y+=.65
const sun=new T.DirectionalLight(0xfff3d7,2.15)
sun.position.set(-6,10,6);sun.castShadow=true
Object.assign(sun.shadow.camera,{left:-8,right:8,top:8,bottom:-8,near:.1,far:32})
sun.shadow.mapSize.set(2048,2048);sun.shadow.normalBias=.025;sun.shadow.radius=3
scene.add(sun,new T.HemisphereLight(0xfffff8,0xffe2c8,1.64))
function put(p,o,x,y,z){o.position.set(x,y,z);p.add(o);return o}
const group=(p,x=0,y=0,z=0)=>put(p,new T.Group(),x,y,z)
const island=group(scene,0,-.65),bins=[],trees=[],bugs=[],birds=[],clouds=[]
const mats=new Map()
function mesh(p,g,c,x,y,z){
 if(!mats.has(c))mats.set(c,new T.MeshStandardMaterial({color:c,roughness:.84}))
 const o=put(p,new T.Mesh(g,mats.get(c)),x,y,z)
 o.receiveShadow=o.castShadow=true;return o
}
const sphere=new T.SphereGeometry(1,24,16)
function ball(p,c,x,y,z,w,h=w,d=w){
 const o=mesh(p,sphere,c,x,y,z);o.scale.set(w,h,d);return o
}
function box(p,c,x,y,z,w,h,d,r=.08){return mesh(p,new RoundedBoxGeometry(w,h,d,3,r),c,x,y,z)}
function rod(p,c,x,y,z,top,bottom,h){return mesh(p,new T.CylinderGeometry(top,bottom,h,32),c,x,y,z)}
let seed=222
function rnd(){seed=seed*16807%2147483647;return seed/2147483647}
const green=['#528f46','#8bbf43','#63a344','#b1cc46','#308764'],white='#fffefa'
function shadow(p,x,y,z,w,d,strength=.38){
 const cv=document.createElement('canvas');cv.width=cv.height=128
 const ctx=cv.getContext('2d'),grad=ctx.createRadialGradient(64,64,0,64,64,64)
 grad.addColorStop(0,'#233f22');grad.addColorStop(1,'transparent');ctx.fillStyle=grad;ctx.fillRect(0,0,128,128)
 const o=put(p,new T.Mesh(new T.PlaneGeometry(w,d),new T.MeshBasicMaterial({map:new T.CanvasTexture(cv),transparent:true,opacity:strength,depthWrite:false})),x,y,z)
 o.rotation.x=-Math.PI/2
}
shadow(scene,0,-2.25,0,13,7,.22)
function layer(c,y,points){
 const curve=new T.SplineCurve(points.map(([x,y])=>new T.Vector2(x,y)))
 const o=mesh(island,new T.LatheGeometry(curve.getPoints(40),128),c,0,y,0)
 o.scale.z=.69
}
layer('#b57345',0,[[0,-1.38],[3.3,-1.23],[4.65,-.85],[5.05,-.4],[4.95,-.18],[4.4,-.18],[0,-.18]])
layer('#9dcc50',0,[[0,-.56],[4.6,-.54],[5.18,-.44],[5.32,-.19],[5.1,.01],[4.4,.055],[0,.055]])
for(let i=0;i<58;i++){
 const a=i*2.4,s=.08+rnd()*.14
 ball(island,i%3?'#d39a60':'#8e563b',4.84*Math.sin(a),-.57-rnd()*.21,3.34*Math.cos(a),s,s*.66,s)
}
for(let i=0;i<6;i++)ball(island,i%2?'#9ac843':'#87b948',-3.7+i*1.5,.03,-1.45,1.43,.38+rnd()*.38,1.25)
function tree(x,z,s,j){
 const p=group(island,x,.03,z);p.scale.setScalar(s);p.userData.tree=true;trees.push(p)
 rod(p,'#905736',0,.65,0,.085,.15,1.3)
 if(j<3){
 for(let k=0;k<3;k++){
 const geo=new T.LatheGeometry(new T.SplineCurve([[0,0],[.7-.1*k,.04],[.74-.1*k,.22],[.46-.08*k,.86],[.12,1.44],[0,1.49]].map(a=>new T.Vector2(...a))).getPoints(28),32)
 mesh(p,geo,[['#197557','#208a5e','#399d66'],['#488931','#62a334','#86bb35'],['#266e57','#35895a','#55a362']][j][k],0,.61+k*.53,0)
 }
 }else{
 for(const [u,v,r] of [[0,1.91,.83],[-.48,1.53,.55],[.47,1.6,.6],[0,1.54,.73]])ball(p,green[j-2],u,v,0,r,r*1.15,r)
 }
 shadow(island,x,.07,z,2,1.3)
}
;[[-4.35,-.4,.72,3],[-3.52,-1.25,1.05,0],[-2.55,-1.7,1.26,1],[-1.63,-1.85,.88,0],[-.62,-2.05,.87,3],[.4,-2.2,.68,2],[2.68,-1.86,.9,1],[3.52,-1.15,1.1,2],[4.35,-.34,.72,5],[-3.25,.12,.72,1],[2.56,-.45,.66,3]].forEach(a=>tree(...a))
const mill=group(island,1.42,0,-1.3)
rod(mill,white,0,1.8,0,.09,.22,3.6)
const fan=group(mill,0,3.53,.18)
fan.scale.setScalar(.74)
for(let k=0;k<3;k++){
 const blade=group(fan);blade.rotation.z=k*2.0944
 ball(blade,white,.04,.84,0,.115,.88,.06).rotation.z=-.1
}
ball(fan,'#eaad54',0,0,.08,.19)
for(let i=0;i<85;i++){
 const x=rnd()*9.6-4.8,z=Math.abs(x)>3.85?rnd()*1.9-.5:rnd()*1.4-1.15
 const s=.19+rnd()*.42
 ball(island,green[i%5],x,.18,z,s,s*(.7+rnd()*.5),s)
}
for(let i=0;i<150;i++){
 const x=rnd()*9.8-4.9,z=(.2+rnd()*.76)*Math.sqrt(1-(x/5)**2)*3.44
 if(Math.abs(x)<3.94 && z>.45 && z<3.22-.083*x*x)continue
 const p=group(island,x,.08,z)
 if(i%6===0){ball(p,'#c1bb9c',0,.04,0,.22,.14,.17);continue}
 for(let k=-1;k<2;k++)ball(p,green[i%4],k*.075,.08,0,.047,.16+rnd()*.09,.048).rotation.z=-k*.6
 if(i%3===0){
 for(let k=0;k<5;k++)ball(p,i%2?white:'#ffb640',.085*Math.cos(k*1.257),.29+.085*Math.sin(k*1.257),.03,.064)
 ball(p,'#ed931b',0,.29,.08,.06)
 }
}
for(const x of [-4.32,-4,-2.78,-2.45,1.22,1.46,3.91,4.24]){
 const p=group(island,x,.08,3.34*Math.sqrt(1-x*x/26))
 const h=.18+rnd()*.18
 rod(p,'#619731',0,h/2,0,.02,.02,h)
 for(let k=0;k<6;k++)ball(p,white,.089*Math.cos(k*1.047),h+.089*Math.sin(k*1.047),0,.059)
 ball(p,'#ffae22',0,h,.05,.069)
}
const icons=[
'M20 4H12V10C12 14 8 14 8 19V31Q8 34 11 34H21Q24 34 24 31V19C24 14 20 14 20 10Z M9 20H23V28H9Z M12 8H20',
'M6 5H19L26 12V33H6Z M19 5V13H26 M11 18H21 M11 23H21 M11 28H18',
'M2 12L16 5L30 12V27L16 34L2 27Z M2 12L16 19L30 12 M16 19V34 M9 9L23 16V21',
'M12 4H20V10Q26 14 24 19L23 22L24 30Q24 34 20 34H12Q8 34 8 30L9 22L8 19Q6 14 12 10Z M12 9H20 M9 18H23 M9 25H23',
'M7 8Q16 1 25 8V30Q16 36 7 30Z M7 8Q16 14 25 8 M7 27Q16 32 25 27 M14 8H18',
'M13 12L9 5L16 7L23 5L19 12Q35 31 23 33H9Q-3 31 13 12Z M11 12H21 M11 28Q8 25 13 20']
export const types=['glass','paper','cardboard','plastic','metal','trash'],names=['玻璃','纸张','纸板','塑料','金属','其他垃圾'],colors=['#45b492','#589dd4','#c18b59','#edad36','#728ea4','#9984bb']
types.forEach((name,i)=>{
 const x=(i-2.5)*1.34,z=2.38-x*x*.086,p=group(island,x,.08,z)
 p.rotation.y=x*.068;p.userData.index=i
 const c=colors[i]
 shadow(p,0,.005,0,2.15,2.2,.68)
 box(p,c,0,.68,0,1.12,1.35,1,.155)
 box(p,'#284837',0,1.35,0,1.04,.03,.94)
 const lid=group(p,0,1.37,-.49)
 box(lid,c,0,.09,.49,1.24,.22,1.12,.085)
 box(lid,c,0,.211,.52,.52,.09,.22,.045)
 const cv=document.createElement('canvas');cv.width=cv.height=256
 const ctx=cv.getContext('2d');ctx.scale(6,6);ctx.translate(5.33,2);ctx.strokeStyle='white';ctx.lineWidth=2.7;ctx.lineJoin=ctx.lineCap='round';ctx.stroke(new Path2D(icons[i]))
 const decal=put(p,new T.Mesh(new T.PlaneGeometry(.84,.84),new T.MeshBasicMaterial({map:new T.CanvasTexture(cv),transparent:true})),0,.74,.506)
 bins.push({p,lid,body:p.children[1],decal})
})
for(const [x,y,z,s] of [[-6.6,2.5,-3,.72],[6.5,1.55,-4,.87],[4.7,2.63,-4,.38],[-5,.95,-4,.35]]){
 const p=group(scene,x,y,z);p.scale.setScalar(s);clouds.push(p)
 for(const [u,v,r] of [[0,0,.76],[-.77,-.24,.5],[.74,-.21,.57],[0,-.38,.69]]){
 const o=ball(p,white,u,v,0,r,r*.82,r);o.castShadow=o.receiveShadow=false
 }
}
for(let i=0;i<4;i++){
 const p=group(island);bugs.push(p)
 for(const side of [-1,1]){
 const wing=group(p);ball(wing,i%2?'#ff9922':'#fffbd9',side*.11,0,0,.12,.035,.16)
 }
}
for(let i=0;i<2;i++){
 const p=group(scene);birds.push(p)
 ball(p,'#ffdf85',0,0,0,.23,.15,.14);ball(p,'#ff9b24',.23,0,0,.1,.05,.06);ball(p,'#382a20',.1,.05,.12,.028)
 for(const k of [-1,1])ball(p,'#cf7632',-.05,.08,.14*k,.22,.07,.1)
}
let zoom=1,angle=0,drag=null,hover=null,active=-1,locked=false,parallax=0
const ray=new T.Raycaster()
function reset(){angle=parallax=0;zoom=1;hover=null;tip.style.display='none'}
function pick(e){
 const r=canvas.getBoundingClientRect()
 ray.setFromCamera(new T.Vector2(2*(e.clientX-r.left)/r.width-1,1-2*(e.clientY-r.top)/r.height),cam)
 let obj=ray.intersectObject(island)[0]?.object
 while(obj && obj.parent!==island)obj=obj.parent
 return obj
}
canvas.onpointerdown=e=>{if(!locked){canvas.setPointerCapture(e.pointerId);drag=[e.clientX,angle]}}
canvas.onpointermove=e=>{
 if(locked)return
 const r=canvas.getBoundingClientRect()
 parallax=((e.clientX-r.left)/r.width-.5)*.16
 if(drag)angle=drag[1]+(e.clientX-drag[0])*.009
 hover=drag?null:pick(e)?.userData.index
 tip.style.display=hover==null?'none':'block'
 if(hover!=null){tip.textContent=names[hover];tip.style.left=e.clientX-r.left+'px';tip.style.top=e.clientY-r.top-18+'px'}
}
canvas.onpointerup=e=>{
 if(drag&&Math.abs(drag[0]-e.clientX)<5){const o=pick(e);if(o?.userData.tree)o.userData.tap=performance.now()}
 drag=null
}
canvas.onpointercancel=()=>drag=null
canvas.onpointerleave=()=>{hover=null;tip.style.display='none';parallax=0}
canvas.ondblclick=()=>{if(!locked)reset()}
canvas.onwheel=e=>{if(!locked){e.preventDefault();zoom=T.MathUtils.clamp(zoom-e.deltaY*.0006,.72,1.45)}}
export const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches
export function scan(on){locked=on;drag=null;reset();zoom=on?1.07:1}
export function select(i){active=i}
export function target(i){
 const v=bins[i].p.localToWorld(new T.Vector3(0,1.4,0)).project(cam)
 return [(1+v.x)*canvas.clientWidth/2,(1-v.y)*canvas.clientHeight/2]
}
new ResizeObserver(()=>{
 const w=canvas.clientWidth,h=canvas.clientHeight
 renderer.setPixelRatio(Math.min(devicePixelRatio,1.6));renderer.setSize(w,h,false)
 cam.top=Math.max(3.86,5.95*h/w);cam.bottom=-cam.top;cam.right=cam.top*w/h;cam.left=-cam.right;cam.updateProjectionMatrix()
 clouds.forEach((p,i)=>p.visible=i>=2||cam.right>8.1)
}).observe(canvas)
function tick(ms){
 const t=reduced?0:ms/1000
 const ease=(a,b)=>reduced?b:a+(b-a)*.14
 island.rotation.y=ease(island.rotation.y,angle+parallax)
 island.position.y=-.65+.045*Math.sin(t*1.5)
 cam.zoom=ease(cam.zoom,zoom);cam.updateProjectionMatrix()
 fan.rotation.z=t*.55
 clouds.forEach((p,i)=>{p.userData.base??=p.position.x;p.position.x=p.userData.base+.3*Math.sin(t*.42+i)})
 trees.forEach((p,i)=>p.rotation.z=.023*Math.sin(t*1.8+i)+.2*Math.sin(Math.max(0,1-(ms-(p.userData.tap??-1000))/700)*6.28))
 bugs.forEach((p,i)=>{
 p.position.set((i%2?1:-1)*(3.9+1.1*Math.sin(t*.68+i)),1.9+Math.sin(t*1.47+i*4)*.6+i*.28,1+Math.sin(t+i))
 p.children.forEach((w,k)=>w.rotation.z=(k?1:-1)*(.55+.72*Math.sin(t*13)))
 })
 birds.forEach((p,i)=>{p.position.set(-3+i*.85+Math.sin(t*.46)*1.8,3.18-i*.39+.26*Math.sin(t*1.55+i),-1);p.children.slice(3).forEach(w=>w.rotation.z=.76*Math.sin(t*8+i))})
 bins.forEach(({p,lid,body},i)=>{
 lid.rotation.x=ease(lid.rotation.x,i===active?-1.85:i===hover?-.22:0)
 p.position.y=ease(p.position.y,hover===i||active===i?.21:.08)
 body.material.emissive.setHex(active===i?0x48521b:0)
 })
 renderer.render(scene,cam);requestAnimationFrame(tick)
}
tick(0)
