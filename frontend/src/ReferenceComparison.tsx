import { useEffect, useState } from 'react';

const categories = ['Геометричні параметри','Проєкції й контури','Характерні точки','Послідовність побудови','Розміри й оформлення'];
const normalize = (s:string) => s.normalize('NFC').trim().replace(/\s+/g,' ').toLocaleLowerCase('uk');
const identity = (task:string,variant:string) => [normalize(task),normalize(variant)];
function Attachment({label,onFile}:{label:string;onFile:(file?:File)=>void}) {
  const [url,setUrl] = useState('');
  const [name,setName] = useState('');
  const [image,setImage] = useState(false);
  useEffect(()=>()=>{if(url)URL.revokeObjectURL(url);},[url]);
  return <div>
    <label>{label} <input type="file" accept="application/pdf,image/png,image/jpeg,image/webp" onChange={e=>{
      const file=e.target.files?.[0];
      if(!file)return;
      if(!['application/pdf','image/png','image/jpeg','image/webp'].includes(file.type)||file.size>12*1024*1024){
        setUrl('');setName('Потрібен PDF або JPG/PNG/WEBP до 12 МіБ');onFile();return;
      }
      setName(file.name);setImage(file.type.startsWith('image/'));setUrl(URL.createObjectURL(file));onFile(file);
    }}/></label>
    {url?<><a href={url} target="_blank" rel="noreferrer">{name}</a>
      {image&&<img src={url} alt={label} style={{display:'block',maxWidth:'100%',maxHeight:260}}/>}</>:<p>{name}</p>}
  </div>;
}
type Row = {key:string; feature:string; expected:string; reference:string; numeric:boolean};
type Facts = Record<string,string|number|null> & {code:string|null;variant:string|null};
async function encode(file:File) {
  if(!file.size||file.size>6*1024*1024)throw new Error('Кожен файл має бути до 6 МіБ.');
  const base64=await new Promise<string>((resolve,reject)=>{
    const reader=new FileReader();reader.onload=()=>resolve(String(reader.result).split(',')[1]);reader.onerror=reject;reader.readAsDataURL(file);
  });
  return {mime:file.type,base64};
}
export function ReferenceComparison({dimensions, observations}:{dimensions:Record<string,number>;observations:Record<string,string>}) {
  const [ids,setIds]=useState(['','','','']);
  const [files,setFiles]=useState<(File|undefined)[]>([undefined,undefined,undefined]);
  const [busy,setBusy]=useState(false);
  const [notes,setNotes]=useState<string[]>([]);
  const [rows,setRows]=useState<Row[]>(()=>[
    ...([['height','Висота конуса'],['diameter','Діаметр основи'],['section_height','Висота горизонтального перерізу'],['section_diameter','Діаметр перерізу']] as const)
      .filter(([key])=>key in dimensions).map(([key,feature])=>({key,feature,expected:String(dimensions[key]),reference:'',numeric:true})),
    ...categories.slice(1).map((feature,i)=>{
      const key=['views','points','sequence','formatting'][i];
      return {key,feature,expected:observations[key]||'',reference:'',numeric:false};
    }),
  ]);
  const [checked,setChecked]=useState(false);
  const a=identity(ids[0],ids[1]), b=identity(ids[2],ids[3]);
  const complete=[...a,...b].every(Boolean);
  const same=complete&&a.every((value,i)=>value===b[i]);
  async function read() {
    const [task,reference,guide]=files;
    if(!task||!reference)return;
    setBusy(true);setNotes([]);setChecked(false);
    try {
      const response=await fetch('/api/drawing-sheet/reference',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({confirm:true,task:await encode(task),reference:await encode(reference),guide:guide?await encode(guide):null})});
      const data=await response.json();
      if(!response.ok)throw new Error(typeof data.detail==='string'?data.detail:'Не вдалося прочитати документи.');
      const t:Facts=data.task,r:Facts=data.reference;
      setIds([t.code,t.variant,r.code,r.variant].map(v=>v??''));
      setRows(old=>old.map(row=>({...row,reference:String(r[row.key]??'')})));
      setNotes(['Перевірте розпізнані поля. Зіставлення запускається окремою кнопкою.',
        ...Object.entries(dimensions).flatMap(([key,value])=>typeof t[key]==='number'&&Math.abs(t[key]-value)>1e-8?
          [`Параметр умови (${rows.find(row=>row.key===key)?.feature}): ${t[key]} мм, а в обчисленій сцені ${value} мм. Перевірте вихідні дані розв’язку.`]:[]),
        ...data.notes,...data.task.evidence.map((v:string)=>'Умова: '+v),...data.reference.evidence.map((v:string)=>'Зразок: '+v)]);
    }catch(e){setNotes([e instanceof Error?e.message:'Не вдалося прочитати файли.']);}
    finally{setBusy(false);}
  }
  const field=(i:number,label:string)=><label>{label} <input value={ids[i]} onChange={e=>{setChecked(false);setIds(old=>old.map((v,j)=>i===j?e.target.value:v));}}/></label>;
  function report(row:Row) {
    if(!row.expected.trim()||!row.reference.trim())return 'Не перевірено: бракує даних.';
    if(row.numeric){
      const [x,y]=[row.expected,row.reference].map(v=>Number(v.replace(',','.')));
      if(!Number.isFinite(x)||!Number.isFinite(y))return 'Вкажіть числові значення в мм.';
      return Math.abs(y-x)<1e-8?'Збіг':`Розбіжність: зразок ${y} мм, розв’язок ${x} мм (Δ ${(y-x).toFixed(3)} мм).`;
    }
    return normalize(row.expected)===normalize(row.reference)?'Збіг за внесеним описом':
      `Різні внесені описи: «${row.expected}» / «${row.reference}». Звірте геометричний зміст.`;
  }
  return <details>
    <summary>Порівняти з університетським зразком</summary>
    <p>Файли відкриваються локально. Внесіть читабельні дані вручну або підтвердьте надсилання одного запиту до OpenAI. Пікселі фото не визначають точних розмірів, а готовий рисунок сам по собі не підтверджує порядок побудови.</p>
    {['Умова','Еталонне креслення','Методичка (необов’язково)'].map((label,i)=><Attachment key={label} label={label} onFile={file=>{
      setChecked(false);setIds(['','','','']);setNotes([]);setRows(old=>old.map(row=>({...row,reference:''})));
      setFiles(old=>old.map((v,j)=>i===j?file:v));
    }}/>)}
    <button disabled={busy||!files[0]||!files[1]} onClick={()=>void read()}>Зчитати документи · підтвердити один запит OpenAI</button>
    {notes.length>0&&<ul>{notes.map((note,i)=><li key={i}>{note}</li>)}</ul>}
    <div className="zoom-controls">{field(0,'Код задачі з умови')}{field(1,'Варіант умови')}{field(2,'Код задачі зі зразка')}{field(3,'Варіант зразка')}</div>
    {rows.map((row,i)=><fieldset key={i}><legend>{row.feature}</legend>
      {(['expected','reference'] as const).map((key,j)=><label key={key}>{j===0?'Розв’язок':'Зразок'}{row.numeric?', мм':''} <input
        readOnly={row.numeric&&j===0} value={row[key]} onChange={e=>{setChecked(false);setRows(old=>old.map((r,k)=>k===i?{...r,[key]:e.target.value}:r));}}/></label>)}
      {checked&&same&&<p>{report(row)}</p>}
    </fieldset>)}
    <button onClick={()=>setChecked(true)}>Звірити внесені дані</button>
    {checked&&<p role="status">{!complete?'Звірку зупинено: вкажіть код і варіант обох робіт.':!same?
      'Звірку зупинено: код або варіант задачі відрізняється.':'Код і варіант збігаються за внесеними даними. Перегляньте розбіжності по кожному полю.'}</p>}
  </details>;
}
