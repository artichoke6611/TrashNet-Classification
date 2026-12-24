import {types,names,colors,scan,select,target,reduced} from './scene.js'
const $=s=>document.querySelector(s), wait=ms=>new Promise(r=>setTimeout(r,reduced?0:ms))
const body=document.body, file=$('#file'), status=$('#status'), panel=$('aside'), fly=$('#flying')
let busy=false,url
$('#help').onclick=()=>$('dialog').showModal()
$('#close').onclick=()=>$('dialog').close()
$('#full').onclick=()=>document.fullscreenElement?document.exitFullscreen():body.requestFullscreen()
$('#upload').onclick=()=>file.click()
file.onchange=()=>{if(file.files[0])run(file.files[0]);file.value=''}
window.ondragover=e=>{e.preventDefault();body.classList.add('drag')}
window.ondragleave=()=>body.classList.remove('drag')
window.ondrop=e=>{e.preventDefault();body.classList.remove('drag');if(e.dataTransfer.files.length)run(e.dataTransfer.files[0])}
types.forEach((type,i)=>{
 const b=document.createElement('button')
 b.innerHTML='<img src="/sample/'+type+'" alt="'+names[i]+'示例">'
 b.onclick=()=>run(b.firstChild.src);$('#gallery').append(b)
})
function enable(on){
 busy=!on
 document.querySelectorAll('#actions button').forEach(b=>b.disabled=!on)
}
const percent=v=>v>0&&v<.0001?'&lt;0.01%':(v*100).toFixed(2)+'%'
async function run(input){
 if(busy||!panel.hidden)return
 enable(false)
 try{
 const blob=typeof input==='string'?await (await fetch(input)).blob():input
 if(blob.size>10485760)throw Error('图片过大，请选择 10 MB 以内的图片')
 status.textContent='正在分析图片…';$('#upload span').textContent='识别中'
 scan(true);body.classList.add('busy')
 const [res]=await Promise.all([fetch('/predict',{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:blob}),wait(1000)])
 if(!res.ok)throw Error(res.status===413?'图片过大，请缩小后重试':'请使用有效的 JPG、PNG 或 WebP 图片')
 const data=await res.json(),order=types.map((k,i)=>({i,v:data[k]})).sort((a,b)=>b.v-a.v)
 const {i,v}=order[0]
 url=URL.createObjectURL(blob);fly.src=$('#preview').src=url
 $('aside h2').textContent=names[i];$('#score').innerHTML=percent(v)
 $('#bars').innerHTML=order.map(({i,v})=>'<div class="bar">'+names[i]+'<div><i style="background:'+colors[i]+';width:'+v*100+'%"></i></div><span>'+percent(v)+'</span></div>').join('')
 $('#note').textContent=v<.6?'模型把握较低，建议换个角度再拍一张。':['玻璃易碎，请轻放，破损时先包好。','保持纸张干燥，去除塑料封面和金属夹。','拆掉胶带，将纸箱压平后投放。','倒空容器并清洁，按当地标识投放。','清空金属罐，注意尖锐边缘。','请核对当地分类要求，电池等需专门回收。'][i]
 body.classList.remove('busy');status.textContent='正在投放…';select(i)
 await wait(390)
 if(!reduced){
 const [x,y]=target(i)
 Object.assign(fly.style,{display:'block',left:x+'px',top:y+'px'})
 await fly.animate([{transform:'translate(-50%,-320%) scale(1.3) rotate(-8deg)',opacity:0},{transform:'translate(-50%,-260%) scale(1.15)',opacity:1,offset:.38},{transform:'translate(-50%,-50%) scale(.1)',opacity:0}],{duration:940,easing:'ease-in'}).finished
 fly.style.display='none'
 }
 select(-1);await wait(330);scan(false)
 body.classList.add('done');panel.hidden=false;$('#again').focus({preventScroll:true})
 }catch(err){
 status.textContent=err instanceof TypeError?'无法连接识别服务，请检查本地服务是否运行':err.message
 scan(false);select(-1);body.classList.remove('busy');enable(true)
 }finally{$('#upload span').textContent='上传图片'}
}
$('#again').onclick=()=>{
 URL.revokeObjectURL(url);enable(true);panel.hidden=true;body.classList.remove('done');scan(false)
 status.textContent='或拖拽图片到此处';window.scrollTo(0,0);$('#upload').focus({preventScroll:true})
}
