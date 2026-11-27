import { useEffect, useState, type FormEvent } from 'react';
import { clampZoom, fullResultStep, nextStep, previousStep, type Point } from './lesson.ts';
import { DrawingSheet } from './DrawingSheet.tsx';

export type Kind = 'point' | 'segment' | 'line-plane' | 'section';
export type Scheme = 'first-angle' | 'third-angle';
export type Solid = 'prism' | 'pyramid';
export type RoundSolid = 'cylinder' | 'cone' | 'sphere';
type XY = { x: number; y: number };
type Mark = { label: string; role: 'given' | 'result' | 'construction' | 'annotation'; at: XY };
type Stroke = { role: 'given' | 'plane' | 'result' | 'center' | 'construction'; closed: boolean; hidden?: boolean; points: XY[] };
type View = { id: 'front' | 'top' | 'right'; marks: Mark[]; strokes: Stroke[] };
type Frame = { title: string; explanation: string; guides: boolean; views: View[];
  guide_labels?:string[]; projectors?:{from_view:View['id'];to_view:View['id'];start:XY;end:XY}[];
  paper?: { tools: string; instructions: string[] } };
export type Solution = { preferred_views?: View['id'][]; scheme: Scheme; unit: 'mm'; task: { kind: string } & Record<string, unknown>;
  result: { kind: string; points: Point[] }; steps: Frame[];
  planning?: { method: string; trace: { goal:string; output:string; output_type:string; relation:string; args:string[]; method:string; reason:string }[] } };

const kinds: Record<Kind, string> = {
  point: 'A · Проєкції точки',
  segment: 'A · Проєкції відрізка',
  'line-plane': 'B · Перетин прямої з площиною',
  section: 'C · Переріз багатогранника',
};

const resultNames: Record<string, string> = {
  multiple: 'Кілька компонентів перерізу', circle: 'Коло', ellipse: 'Еліптичний переріз',
  projection: 'Три ортогональні вигляди', construction: 'Побудову завершено',
  parabola: 'Параболічний переріз', hyperbola: 'Гіперболічний переріз',
  triangle: 'Трикутник', rectangle: 'Прямокутник',
  point: 'Точка', segment: 'Відрізок', parallel: 'Паралельні, перетину немає',
  contained: 'Пряма належить площині', empty: 'Переріз порожній',
  polygon: 'Багатокутник', face: 'Грань',
};

export function xyz(x: number, y: number, z: number): Point {
  return { x, y, z };
}

const numberFormat = new Intl.NumberFormat('uk-UA', { maximumSignificantDigits: 10 });

export function Coordinates({ name, value, onChange }: {
  name: string; value: Point; onChange: (point: Point) => void;
}) {
  return <fieldset>
    <legend>{name}</legend>
    <div className="geometry-fields">
      {(['x', 'y', 'z'] as const).map(axis =>
        <label key={axis}>{axis}
          <input aria-label={`${name} ${axis}`} type="number" min={-1000} max={1000}
            step="any" required value={Number.isNaN(value[axis]) ? '' : value[axis]}
            onChange={event => onChange({ ...value, [axis]: event.target.valueAsNumber })}/>
        </label>
      )}
    </div>
  </fieldset>;
}

function GeometryDrawing({ solution, step, zoom, clean }: {
  solution: Solution; step: number; zoom: number; clean: boolean;
}) {
  const width = 820;
  const height = 620;
  const paired = solution.preferred_views?.length === 2 && !solution.preferred_views.includes('right');
  const panelWidth = paired ? width : width / 2;
  const panelHeight = height / 2;
  const firstAngle = solution.scheme === 'first-angle';
  const final = solution.steps[fullResultStep(solution.steps.length)];
  const bounds = (values: number[]) => [Math.min(0, ...values), Math.max(0, ...values)] as const;
  const points = (id: View['id']) => {
    const view = final.views.find(view => view.id === id)!;
    return [...view.marks.map(mark => mark.at), ...view.strokes.flatMap(stroke => stroke.points)];
  };
  const front = points('front');
  const top = points('top');
  const right = points('right');
  const xBounds = bounds([...front, ...top].map(point => point.x));
  const zBounds = bounds([...front, ...right].map(point => point.y));
  const depthBounds = bounds([...right.map(point => point.x), ...top.map(point => -point.y)]);
  const span = ([min, max]: readonly [number, number]) => Math.max(1, max - min);
  const scale = Math.min(30, 270 / span(xBounds), 200 / span(zBounds), 200 / span(depthBounds));
  const center = ([min, max]: readonly [number, number]) => (min + max) / 2;
  const col = (id: View['id']) => paired ? 0 : Number(id === 'right' ? !firstAngle : firstAngle);
  const row = (id: View['id']) => Number((id === 'top') === firstAngle);
  const x = (value: number, id: View['id']) =>
    (col(id) + 0.5) * panelWidth + (value - center(id === 'right' ? depthBounds : xBounds)) * scale;
  const y = (value: number, id: View['id']) =>
    (row(id) + 0.5) * panelHeight + (value - (id === 'top' ? -center(depthBounds) : center(zBounds))) * scale;

  const { views, guides } = solution.steps[step];
  const current = Object.fromEntries(views.map(view => [view.id, view]));
  const titles = { front: 'Π₂ · Фронтальний (x, z)', top: 'Π₁ · Зверху (x, y)', right: 'Π₃ · Профільний (y, z)' };
  const subscripts = { front: '₂', top: '₁', right: '₃' };
  return <svg role="img" aria-label="Проєкції геометричної задачі"
    viewBox={`${(width - width / zoom) / 2} ${(height - height / zoom) / 2} ${width / zoom} ${height / zoom}`}>
    {!paired && !clean && guides && current.front.marks.length > 0 && <line className="geometry-guide"
      x1={(col('right') + 0.5) * panelWidth - 110} y1={(row('top') + 0.5) * panelHeight + 110}
      x2={(col('right') + 0.5) * panelWidth + 110} y2={(row('top') + 0.5) * panelHeight - 110}/>}
    {!clean && guides && current.front.marks.filter(mark=>mark.role!=='annotation' && (!solution.steps[step].guide_labels || solution.steps[step].guide_labels!.includes(mark.label))).map(mark => {
      const plan = current.top.marks.find(m=>m.label===mark.label)?.at;
      const side = current.right.marks.find(m=>m.label===mark.label)?.at;
      if(!plan || !side)return null;
      const sx = x(side.x, 'right');
      const ty = y(plan.y, 'top');
      const fx = x(mark.at.x, 'front');
      const fz = y(mark.at.y, 'front');
      return <g key={mark.label} data-guide={mark.label} className="geometry-guide">
        <line x1={fx} x2={fx} y1={fz} y2={ty}/>
        {!paired && <line x1={fx} x2={sx} y1={fz} y2={fz}/>}
        {!paired && <polyline points={`${fx},${ty} ${sx},${ty} ${sx},${fz}`}/>}
      </g>;
    })}
    {!clean && solution.steps[step].projectors?.map((line,i)=><line key={'projector'+i} className="geometry-guide"
      x1={x(line.start.x,line.from_view)} y1={y(line.start.y,line.from_view)}
      x2={x(line.end.x,line.to_view)} y2={y(line.end.y,line.to_view)}/>)}
    {views.filter(view => !solution.preferred_views || solution.preferred_views.includes(view.id)).map(view => {
      const marks = new Map<string, Mark[]>();
      for (const mark of view.marks) {
        if (clean && (mark.role === 'construction' || (mark.role==='annotation' && mark.label!=='l'))) continue;
        const key = `${mark.at.x},${mark.at.y},${mark.role === 'construction' ? 'auxiliary' : 'main'}`;
        marks.set(key, [...(marks.get(key) ?? []), mark]);
      }
      return <g key={view.id} data-view={view.id}>
        <text x={col(view.id) * panelWidth + 20} y={row(view.id) * panelHeight + 24}>{titles[view.id]}</text>
        {!clean && <>
          <line className="geometry-axis" x1={col(view.id) * panelWidth + 36} x2={(col(view.id) + 1) * panelWidth - 36}
            y1={y(0, view.id)} y2={y(0, view.id)}/>
          <line className="geometry-axis" x1={x(0, view.id)} x2={x(0, view.id)}
            y1={row(view.id) * panelHeight + 36} y2={(row(view.id) + 1) * panelHeight - 26}/>
        </>}
        <text className="geometry-origin" x={x(0, view.id) + 4} y={y(0, view.id) + 15}>O</text>
        {view.strokes.map((stroke, i) => {
          if (clean && stroke.role === 'construction') return null;
          const coordinates = stroke.points.map(point => `${x(point.x, view.id)},${y(point.y, view.id)}`);
          const Element = stroke.closed ? 'polygon' : 'polyline';
          return <Element key={i} className={`geometry-stroke geometry-${stroke.role}${stroke.hidden ? ' geometry-hidden' : ''}`}
            data-role={stroke.role} data-hidden={stroke.hidden || undefined} points={coordinates.join(' ')}/>;
        })}
        {[...marks.entries()].map(([key, group]) => {
          const { at } = group[0];
          const result = group.some(mark => mark.role === 'result');
          const auxiliary = group[0].role === 'construction';
          const labels = group.map(mark => mark.label + (mark.role==='annotation'?'':subscripts[view.id])).join(' = ');
          return <g key={key}>
            {group[0].role!=='annotation' && <circle data-label={group.map(mark => mark.label).join(' ')} data-u={at.x} data-v={at.y}
              className={result ? 'geometry-result-mark' : 'geometry-given-mark'}
              cx={x(at.x, view.id)} cy={y(at.y, view.id)} r={4}/>}
            <text className="geometry-mark-label" x={x(at.x, view.id) + 7} y={y(at.y, view.id) + (auxiliary ? 15 : -6)}>{labels}</text>
          </g>;
        })}
      </g>;
    })}
  </svg>;
}

export type ExtractedPoint = Record<keyof Point, number | null>;
export type PhotoInputs = {
  scheme: Scheme | null;
  a: ExtractedPoint | null;
  b: ExtractedPoint | null;
  plane_origin: ExtractedPoint | null;
  plane_normal: ExtractedPoint | null;
  solid: Solid | RoundSolid | null;
  base: ExtractedPoint | null;
  width: number | null;
  depth: number | null;
  height: number | null;
  center?: ExtractedPoint | null;
  radius?: number | null;
  vertices?: ExtractedPoint[] | null;
  apex?: ExtractedPoint | null;
  operation?: 'projection' | 'section' | null;
};

export function editablePoint(point: ExtractedPoint | null | undefined): Point {
  return xyz(point?.x ?? NaN, point?.y ?? NaN, point?.z ?? NaN);
}

export async function solveGeometry(task: object): Promise<Solution> {
  const response = await fetch('/api/geometry/solve', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(task), signal: AbortSignal.timeout(10000),
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === 'string' ? body.detail : 'Не вдалося розв’язати задачу. Перевірте дані та стан сервера.');
  }
  return response.json();
}

export function GeometryWorkspace({ review }: { review?: { kind: Kind; inputs: PhotoInputs } } = {}) {
  const inputs = review?.inputs;
  const [kind, setKind] = useState<Kind>(review?.kind ?? 'segment');
  const [scheme, setScheme] = useState<Scheme>(inputs?.scheme ?? 'first-angle');
  const [solid, setSolid] = useState<Solid | ''>(
    inputs ? inputs.solid === 'prism' || inputs.solid === 'pyramid' ? inputs.solid : '' : 'prism',
  );
  const [a, setA] = useState(inputs ? editablePoint(inputs.a) : xyz(10, 10, 10));
  const [b, setB] = useState(inputs ? editablePoint(inputs.b) : xyz(70, 50, 70));
  const [base, setBase] = useState(inputs ? editablePoint(inputs.base) : xyz(10, 10, 0));
  const [origin, setOrigin] = useState(inputs ? editablePoint(inputs.plane_origin) : xyz(0, 0, 40));
  const [normal, setNormal] = useState(inputs ? editablePoint(inputs.plane_normal) : xyz(0, 0, 1));
  const [size, setSize] = useState(inputs
    ? { width: inputs.width ?? NaN, depth: inputs.depth ?? NaN, height: inputs.height ?? NaN }
    : { width: 60, depth: 40, height: 80 });
  const [solution, setSolution] = useState<Solution | null>(null);
  const [revision, setRevision] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  function clearSolution() {
    setSolution(null);
    setError('');
    setRevision(value => value + 1);
  }

  function example(nextKind: Kind, nextSolid: Solid | '') {
    setKind(nextKind);
    setSolid(nextSolid);
    setA(xyz(10, 10, 10));
    setB(xyz(70, 50, 70));
    setBase(xyz(10, 10, 0));
    setOrigin(xyz(0, 0, 40));
    setNormal(xyz(0, 0, 1));
    setSize({ width: 60, depth: 40, height: 80 });
    clearSolution();
  }

  async function solve(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    clearSolution();
    setBusy(true);
    const plane = { origin, normal };
    const fields = {
      point: { a }, segment: { a, b }, 'line-plane': { a, b, plane },
      section: { solid, base, ...size, plane },
    };
    try {
      setSolution(await solveGeometry({ kind, scheme, ...fields[kind] }));
    } catch (error) {
      setError(error instanceof Error ? error.message : 'Не вдалося отримати розв’язок.');
    } finally {
      setBusy(false);
    }
  }

  return <div className="workspace geometry-workspace">
    <aside>
      <h2>{review ? '01 / Перевірте дані' : '01 / Умова задачі'}</h2>
      <form onSubmit={solve} onChange={clearSolution}>
        <fieldset disabled={busy}>
          <label>Тип задачі
            <select value={kind} onChange={event => {
              const nextKind = event.target.value as Kind;
              if (review) setKind(nextKind);
              else example(nextKind, solid);
            }}>
              {Object.entries(kinds).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
            </select>
          </label>
          <label>Схема проєктування
            <select value={scheme} onChange={event => setScheme(event.target.value as Scheme)}>
              <option value="first-angle">Перший кут · зверху під фронтальним</option>
              <option value="third-angle">Третій кут · зверху над фронтальним</option>
            </select>
          </label>
          {kind === 'section' ? <>
            <label>Тіло
              <select aria-label="Тіло" required value={solid} onChange={event => setSolid(event.target.value as Solid)}>
                {review && <option value="">Оберіть тіло</option>}
                <option value="prism">Пряма прямокутна призма</option>
                <option value="pyramid">Піраміда з прямокутною основою</option>
              </select>
            </label>
            <Coordinates name="Початок основи, мм" value={base} onChange={setBase}/>
            <fieldset>
              <legend>Розміри тіла, мм</legend>
              <div className="geometry-fields">
                {(['width', 'depth', 'height'] as const).map((key, index) =>
                  <label key={key}>{['Ширина', 'Глибина', 'Висота'][index]}
                    <input type="number" min={0.001} max={1000} step="any" required value={Number.isNaN(size[key]) ? '' : size[key]}
                      onChange={event => setSize({ ...size, [key]: event.target.valueAsNumber })}/>
                  </label>
                )}
              </div>
            </fieldset>
          </> : <>
            <Coordinates name="Точка A, мм" value={a} onChange={setA}/>
            {kind !== 'point' && <Coordinates name="Точка B, мм" value={b} onChange={setB}/>}
          </>}
          {(kind === 'line-plane' || kind === 'section') && <>
            <Coordinates name="Точка площини, мм" value={origin} onChange={setOrigin}/>
            <Coordinates name="Нормаль площини" value={normal} onChange={setNormal}/>
          </>}
          {!review && <button type="button" className="secondary" onClick={() => example(kind, solid)}>Завантажити приклад</button>}
          <button type="submit">{busy ? 'Обчислюємо…' : review ? 'Підтвердити й розв’язати' : 'Розв’язати задачу'}</button>
        </fieldset>
      </form>
      {error && <p className="error" role="alert">{error}</p>}
    </aside>
    <GeometryResult key={revision} solution={solution} initialMode={review ? 'auto' : 'step'}
      placeholder={review ? 'Перевірте всі поля й підтвердьте умову, щоб побудувати креслення.' : 'Оберіть задачу та введіть дані або завантажте приклад.'}/>
  </div>;
}

type LearningMode = 'auto' | 'step' | 'paper';

export function GeometryResult({ solution, placeholder, initialMode = 'step' }: {
  solution: Solution | null; placeholder: string; initialMode?: LearningMode;
}) {
  const [step, setStep] = useState(0);
  const [zoom, setZoom] = useState(1);
  const [mode, setMode] = useState<LearningMode>(initialMode);
  const [reference, setReference] = useState('');
  const [referenceError, setReferenceError] = useState('');
  useEffect(() => () => { if (reference) URL.revokeObjectURL(reference); }, [reference]);
  function resetDrawing() {
    setStep(0);
    setZoom(1);
  }
  const count = solution?.steps.length ?? 0;
  const active = mode === 'auto' ? fullResultStep(count) : step;
  const frame = solution?.steps[active];
  const onLastStep = active === fullResultStep(count);
  return <section className="drawing">
      <div className="drawing-heading"><h2>02 / Креслення</h2><span>Координати в мм · спільний масштаб</span></div>
      {solution && frame ? <>
        <DrawingSheet solution={solution}/>
        <div className="zoom-controls" role="group" aria-label="Режим навчання">
          {([['auto', 'Автоматичний розв’язок'], ['step', 'Покрокова побудова'], ['paper', 'Для ватману']] as const)
            .map(([value, label]) => <button type="button" key={value} aria-pressed={mode === value}
              className={mode === value ? '' : 'secondary'}
              onClick={() => setMode(value)}>{label}</button>)}
        </div>
        <div className="zoom-controls" aria-label="Масштаб креслення">
          <button type="button" aria-label="Зменшити масштаб" disabled={zoom <= 0.5}
            onClick={() => setZoom(clampZoom(zoom - 0.25))}>−</button>
          <output aria-live="polite">{Math.round(zoom * 100)}%</output>
          <button type="button" aria-label="Збільшити масштаб" disabled={zoom >= 2}
            onClick={() => setZoom(clampZoom(zoom + 0.25))}>+</button>
          <button type="button" className="secondary" onClick={() => setZoom(1)}>Скинути масштаб</button>
        </div>
        <div className={reference ? 'drawing-comparison' : undefined}>
          <GeometryDrawing solution={solution} step={active} zoom={zoom} clean={mode === 'auto'}/>
          {reference && <figure><img src={reference} alt="Завантажене еталонне креслення"/>
            <figcaption>Еталон користувача</figcaption></figure>}
        </div>
        <div className="steps comparison-controls">
          <label>Додати еталонне креслення (JPG, PNG, WEBP)
            <input type="file" accept="image/jpeg,image/png,image/webp" onChange={event => {
              const file = event.target.files?.[0];
              event.target.value = '';
              if (!file) return;
              if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type) || !file.size || file.size > 8 * 1024 * 1024) {
                setReferenceError('Виберіть зображення JPG, PNG або WEBP до 8 МіБ.');
                return;
              }
              setReferenceError('');
              setReference(URL.createObjectURL(file));
            }}/>
          </label>
          {referenceError && <p role="alert">{referenceError}</p>}
          {reference && <>
            <p>Звірте масштаб, порядок виглядів, координати й типи ліній вручну. Еталон відкрито лише в цьому браузері.</p>
            <button type="button" className="secondary" onClick={() => setReference('')}>Прибрати еталон</button>
          </>}
          <details>
            <summary>Діагностика математичного розв’язку</summary>
            {solution.planning?.trace.length ? <details><summary>План геометричного розв’язання</summary>
              <ol>{solution.planning.trace.map((item,index)=><li key={`${item.output}-${index}`}>
                {item.reason} <code>{item.args.join(', ')} → {item.output}</code>
              </li>)}</ol></details> : null}
            <p>Модуль: <code>{solution.task.kind}</code></p>
            <p>Параметри, які отримав рушій:</p>
            <pre>{JSON.stringify(solution.task, null, 2)}</pre>
            <p>Обчислений результат:</p>
            <pre>{JSON.stringify(solution.result, null, 2)}</pre>
            <details><summary>Координати й типи ліній фінального SVG</summary>
              <pre>{JSON.stringify(solution.steps[count - 1].views, null, 2)}</pre>
            </details>
          </details>
        </div>
        <div className="geometry-legend" aria-label="Типи ліній">
          <span>Суцільна · видимі обриси</span>
          <span>Штрихова · невидимі ребра</span>
          <span>Штрихпунктир · осі</span>
          <span>Бірюзова · результат побудови</span>
        </div>
        <div className="steps">
          <p className="eyebrow">{mode === 'auto' ? 'ГОТОВЕ КРЕСЛЕННЯ' : `КРОК ${active + 1} ІЗ ${count}`}</p>
          {mode !== 'auto' && <div aria-live="polite"><h3>{frame.title}</h3><p>{frame.explanation}</p></div>}
          {mode === 'paper' && frame.paper && <div aria-label="Інструкції для ватману">
            <h4>Інструменти</h4>
            <p>{frame.paper.tools}</p>
            <ol>{frame.paper.instructions.map((instruction, index) => <li key={index}>{instruction}</li>)}</ol>
            <p>Виберіть один масштаб для трьох виглядів. Координати нижче наведено в міліметрах від O кожного вигляду.</p>
            {frame.views.map(view => view.marks.length > 0 && <p key={view.id}>
              <strong>{{ front: 'Π₂', top: 'Π₁', right: 'Π₃' }[view.id]} </strong>
              {view.marks.map(mark => `${mark.label} (${numberFormat.format(mark.at.x)}; ${numberFormat.format(mark.at.y)})`).join(' · ')}
            </p>)}
          </div>}
          {onLastStep && <div>
            <strong>{resultNames[solution.result.kind]}</strong>
            {solution.result.points.length > 0 && <ul aria-label="Координати результату в міліметрах">
              {solution.result.points.map((point, index) =>
                <li key={index}>({[point.x, point.y, point.z].map(value => numberFormat.format(value)).join('; ')}) мм</li>
              )}
            </ul>}
          </div>}
          {mode !== 'auto' && <div className="navigation">
            <button className="secondary" disabled={step === 0} onClick={() => setStep(previousStep(step))}>Попередній крок</button>
            <button disabled={onLastStep} onClick={() => setStep(nextStep(step, count))}>Наступний крок</button>
          </div>}
          <button className="full-result secondary" onClick={() => setStep(fullResultStep(count))}>Показати повний розв’язок</button>
          <button className="full-result secondary" onClick={() => {
            if (mode === 'auto') setMode('step');
            resetDrawing();
          }}>Почати спочатку</button>
        </div>
      </> : <div className="steps"><p>{placeholder}</p></div>}
    </section>;
}
