import { useEffect, useState } from 'react';
import type { Solution } from './GeometryWorkspace.tsx';
import { ReferenceComparison } from './ReferenceComparison.tsx';

const defaults = {
  profile:'coursework', format:'A4', orientation:'landscape', scale:'1:2', title:'Інженерна графіка',
  student:'', group:'', helpers:null as boolean|null, dimensions:true, title_position:'bottom-right',
  label_style:'projection', hidden_pattern:'short', views:['front','top','right'],
  left:20, top:5, right:5, bottom:5, main_width:.5, thin_width:.18,
};
type Point = [number, number];
type Operation = {id:string; view:string; tool:string; instruction:string; start:Point; end:Point; points:Point[];
  width:number; length:number; model_length:number|null; approximate:boolean; circle:[number,number,number]|null; angle:number|null};
type Sheet = { svg:string; pdf:string; width:number; height:number; omitted_labels:number;
  scale:number; dimensions:Record<string,number>; steps:{ title:string; tool:string; check:string; lines:Operation[] }[] };
type Method = { options:Partial<typeof defaults>; evidence:string[]; questions:string[] };
const position = (p:Point) => p.map(value => value.toFixed(2)).join('; ');

function PaperPreview({sheet, url, operation}:{sheet:Sheet;url:string;operation?:Operation}) {
  const [mode,setMode] = useState('off');
  const [points,setPoints] = useState<Point[]>([]);
  const [a,b,c]=points;
  const d=b?Math.hypot(a[0]-b[0],a[1]-b[1]):0;
  const u=c?[a[0]-b[0],a[1]-b[1]]:[0,0],v=c?[c[0]-b[0],c[1]-b[1]]:[0,0];
  const angle=Math.atan2(Math.abs(u[0]*v[1]-u[1]*v[0]),u[0]*v[0]+u[1]*v[1])*180/Math.PI;
  const circle=operation?.circle;
  return <>
    <label>Вимірювання <select aria-label="Вимірювання" value={mode} onChange={e=>{setMode(e.target.value);setPoints([]);}}>
      <option value="off">Вимкнено</option><option value="distance">Лінійка · дві точки</option><option value="angle">Кут · три точки</option>
    </select></label>
    <div style={{position:'relative',aspectRatio:sheet.width+'/'+sheet.height}}>
      <img src={url} alt="Попередній перегляд готового аркуша" style={{width:'100%',display:'block'}}/>
      <svg aria-label="Лінійка на аркуші" viewBox={`0 0 ${sheet.width} ${sheet.height}`}
        style={{position:'absolute',inset:0,width:'100%',height:'100%',cursor:mode==='off'?'default':'crosshair'}}
        onClick={e=>{
          if(mode==='off')return;
          const matrix=e.currentTarget.getScreenCTM();
          if(!matrix)return;
          const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(matrix.inverse());
          setPoints(old=>[...(old.length===(mode==='angle'?3:2)?[]:old),[p.x,p.y]]);
        }}>
        {circle?<circle cx={circle[0]} cy={circle[1]} r={circle[2]} stroke="#007d82" strokeWidth=".65" fill="none"/>:
          operation && <polyline points={operation.points.map(p=>p.join(',')).join(' ')} stroke="#007d82" strokeWidth=".65" fill="none"/>}
        <polyline points={points.map(p=>p.join(',')).join(' ')} stroke="#be4200" strokeWidth=".4" fill="none"/>
        {points.map(([x,y],i)=><circle key={i} cx={x} cy={y} r="1" fill="#be4200"/>)}
      </svg>
    </div>
    <output aria-live="polite">{points.length>0 && <>Координати на аркуші: {points.map(p=>'('+position(p)+')').join(' → ')} мм
      {b&&mode==='distance'&&` · ${d.toFixed(2)} мм на аркуші; ${(d/sheet.scale).toFixed(2)} мм у проєкції`}
      {c&&(Math.hypot(...u)*Math.hypot(...v)>0?` · ${angle.toFixed(2)}°`:' · Кут невизначений')}</>}</output>
  </>;
}

async function send<T>(path:string, body:unknown):Promise<T> {
  const response = await fetch('/api/drawing-sheet'+path, {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Перевірте параметри аркуша.');
  return result;
}

export function DrawingSheet({solution}:{solution:Solution}) {
  const [options,setOptions] = useState({...defaults, views:solution.preferred_views ?? defaults.views});
  const [sheet,setSheet] = useState<Sheet>();
  const [step,setStep] = useState(0);
  const [op,setOp] = useState(0);
  const [error,setError] = useState('');
  const [busy,setBusy] = useState(false);
  const [urls,setUrls] = useState<{pdf:string; svg:string}>();
  const [file,setFile] = useState<File>();
  const [method,setMethod] = useState<Method>();
  const set = <K extends keyof typeof defaults>(key:K,value:(typeof defaults)[K]) => setOptions(old=>({...old,[key]:value}));
  useEffect(()=>{
    if(!sheet)return;
    const svg=URL.createObjectURL(new Blob([sheet.svg],{type:'image/svg+xml'}));
    const pdf=URL.createObjectURL(new Blob([Uint8Array.from(atob(sheet.pdf),c=>c.charCodeAt(0))],{type:'application/pdf'}));
    setUrls({svg,pdf});
    return ()=>{URL.revokeObjectURL(svg);URL.revokeObjectURL(pdf);};
  },[sheet]);
  async function run(operation:()=>Promise<void>) {
    setBusy(true);setError('');
    try {await operation();} catch(e){setError(e instanceof Error ? e.message : 'Не вдалося виконати запит.');}
    finally {setBusy(false);}
  }
  const pick = (key:'profile'|'format'|'orientation'|'title_position'|'label_style'|'hidden_pattern', choices:[string,string][]) =>
    <select aria-label={key==='format'?'Формат':undefined} value={options[key]} onChange={e=>set(key,e.target.value)}>{choices.map(([value,label])=><option key={value} value={value}>{label}</option>)}</select>;
  return <details className="steps">
    <summary>Готове креслення на ватмані</summary>
      <form onSubmit={e=>{e.preventDefault();void run(async()=>{setSheet(await send<Sheet>('',{scene:solution,options}));setStep(0);setOp(0);});}}>
        <div className="zoom-controls">
          <label>Профіль {pick('profile',[['coursework','Навчальний чистовий'],['construction','З допоміжними побудовами'],['custom','Користувацький']])}</label>
          <label>Формат {pick('format',[['A4','A4'],['A3','A3']])}</label>
          <label>Орієнтація {pick('orientation',[['landscape','Альбомна'],['portrait','Книжкова']])}</label>
          <label>Масштаб <input value={options.scale} size={6} required onChange={e=>set('scale',e.target.value)}/></label>
        </div>
        <details><summary>Рамка, основний напис і типи ліній</summary>
          <div className="zoom-controls">
            {([['title','Назва'],['student','Студент'],['group','Група']] as const).map(([key,label])=><label key={key}>{label} <input maxLength={96} value={options[key]} onChange={e=>set(key,e.target.value)}/></label>)}
            <label>Основний напис {pick('title_position',[['bottom-right','Унизу праворуч'],['bottom-left','Унизу ліворуч']])}</label>
            <label>Позначення {pick('label_style',[['projection','З індексом вигляду'],['original','Вихідні назви']])}</label>
            <label>Невидимі {pick('hidden_pattern',[['short','Короткий штрих'],['long','Довгий штрих']])}</label>
            {([['left','Ліве поле'],['top','Верхнє поле'],['right','Праве поле'],['bottom','Нижнє поле'],['main_width','Основна лінія'],['thin_width','Тонка лінія']] as const).map(([key,label])=>
              <label key={key}>{label}, мм <input type="number" required min={key.endsWith('width')?.1:5} max={key.endsWith('width')?2:40} step=".01" value={options[key]} onChange={e=>set(key,Number(e.target.value))}/></label>)}
          </div>
        </details>
        <div className="zoom-controls">
          {([['front','Фронтальний'],['top','Зверху'],['right','Профільний']] as const).map(([key,label])=>
            <label key={key}><input type="checkbox" checked={options.views.includes(key)} onChange={e=>set('views',e.target.checked?[...options.views,key]:options.views.filter(v=>v!==key))}/>{label}</label>)}
          <label><input type="checkbox" checked={options.dimensions} onChange={e=>set('dimensions',e.target.checked)}/>Габаритні розміри</label>
          <label>Допоміжні лінії <select value={options.helpers===null?'':String(options.helpers)} onChange={e=>set('helpers',e.target.value===''?null:e.target.value==='true')}>
            <option value="">За профілем</option><option value="true">Зберегти</option><option value="false">Приховати</option></select></label>
          <button disabled={busy || !options.views.length}>Сформувати аркуш</button>
        </div>
      </form>
      <details><summary>Вимоги з методички або зразка</summary>
        <input aria-label="Методичка" type="file" accept="application/pdf,image/png,image/jpeg,image/webp" onChange={e=>{setFile(e.target.files?.[0]);setMethod(undefined);}}/>
        <button disabled={busy || !file} onClick={()=>void run(async()=>{
          if(!file || !file.size || file.size>6*1024*1024)throw new Error('Виберіть PDF або зображення до 6 МіБ.');
          const data=await new Promise<string>((resolve,reject)=>{
            const reader=new FileReader();reader.onload=()=>resolve(String(reader.result).split(',')[1]);reader.onerror=reject;reader.readAsDataURL(file);
          });
          setMethod(await send<Method>('/method',{confirm:true,file:{mime:file.type,base64:data}}));
        })}>Підтвердити один запит до OpenAI</button>
        {method && <><ul>{[...method.evidence,...method.questions].map((item,i)=><li key={i}>{item}</li>)}</ul>
          <button disabled={!Object.keys(method.options).length} onClick={()=>setOptions(old=>({...old,...method.options,profile:'custom'}))}>Застосувати знайдені поля</button></>}
      </details>
      {busy && <p role="status">Зачекайте…</p>}{error && <p role="alert">{error}</p>}
      {sheet && urls && <>
        <ReferenceComparison key={urls.svg} dimensions={sheet.dimensions} observations={{
          views:[...new Set(sheet.steps.flatMap(s=>s.lines.map(line=>line.view)))].filter(v=>!v.startsWith('Аркуш')).join(', '),
          points:solution.steps.at(-1)?.views.flatMap(view=>view.marks.map(mark=>`${view.id} · ${mark.label} (${mark.at.x}; ${mark.at.y})`)).join('; ')||'',
          sequence:solution.steps.map(s=>s.title).join(' → '),
          formatting:`${sheet.width} × ${sheet.height} мм, коефіцієнт масштабу ${sheet.scale}`,
        }}/>
        <p>{sheet.width} × {sheet.height} мм. Для друку відкрийте PDF і виберіть «Фактичний розмір» (100%). Перевірте контрольні 50 мм.</p>
        {!!sheet.omitted_labels && <p>Не вмістилося позначень: {sheet.omitted_labels}. Спробуйте більший аркуш.</p>}
        <PaperPreview key={urls.svg} sheet={sheet} url={urls.svg} operation={sheet.steps[step].lines[op]}/>
        <div className="zoom-controls"><a href={urls.pdf} download="engineering-drawing.pdf">Завантажити PDF</a>
          <a href={urls.svg} download="engineering-drawing.svg">Завантажити SVG</a>
          <a href={urls.pdf} target="_blank" rel="noreferrer">Відкрити PDF для друку</a></div>
        <label>Крок перенесення <select value={step} onChange={e=>{setStep(Number(e.target.value));setOp(0);}}>{sheet.steps.map((s,i)=><option key={s.title} value={i}>{s.title}</option>)}</select></label>
        <label>Операція <select value={op} onChange={e=>setOp(Number(e.target.value))}>{sheet.steps[step].lines.map((l,i)=><option key={l.id} value={i}>{i+1}. {l.view} · {l.tool}</option>)}</select></label>
        <p>{sheet.steps[step].tool}. Відлічуйте міліметри від лівого верхнього кута аркуша, вправо й униз. {sheet.steps[step].check}</p>
        <ol style={{maxHeight:180,overflow:'auto'}}>{sheet.steps[step].lines.slice(op,op+1).map(l=><li key={l.id}>
          <strong>{l.tool} · {l.view}:</strong> {l.instruction} Товщина {l.width} мм.
          {l.circle? ` R${l.circle[2]} мм, Ø${2*l.circle[2]} мм.`: ` Кінець: (${position(l.end)}) мм; довжина ${l.approximate?'≈':''}${l.length} мм.`}
          {l.angle!==null&&` Напрям ${l.angle}° від горизонталі вправо.`}
          {!l.circle&&l.model_length!==null&&` Довжина проєкції до масштабування: ${l.approximate?'≈':''}${l.model_length} мм.`}
          {l.approximate && <> Опорні точки: {l.points.map(p=>'('+position(p)+')').join(', ')}.</>}
        </li>)}</ol>
      </>}
  </details>;
}
