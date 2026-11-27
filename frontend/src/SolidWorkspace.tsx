import { useState, type FormEvent } from 'react';
import { Coordinates, GeometryResult, editablePoint, solveGeometry, xyz, type PhotoInputs, type Scheme, type Solution } from './GeometryWorkspace.tsx';

type Body = 'cylinder' | 'cone' | 'sphere' | 'prism' | 'pyramid';

export function SolidWorkspace({ review }: { review?: { kind: 'round-section' | 'poly-section'; inputs: PhotoInputs } } = {}) {
  const inputs = review?.inputs;
  const initialBody = inputs?.solid;
  const initialPolygonal = initialBody === 'prism' || initialBody === 'pyramid';
  const [body, setBody] = useState<Body | ''>(review
    ? initialBody && initialPolygonal === (review.kind === 'poly-section') ? initialBody : ''
    : 'cylinder');
  const [operation, setOperation] = useState(inputs?.operation ?? 'section');
  const [scheme, setScheme] = useState<Scheme>(inputs?.scheme ?? 'first-angle');
  const [center, setCenter] = useState(inputs ? editablePoint(inputs.center) : xyz(0, 0, 0));
  const [radius, setRadius] = useState(inputs ? inputs.radius ?? NaN : 30);
  const [height, setHeight] = useState(inputs ? inputs.height ?? NaN : 70);
  const [baseZ, setBaseZ] = useState(inputs
    ? new Set(inputs.vertices?.map(p => p.z)).size === 1 ? inputs.vertices?.[0].z ?? NaN : NaN : 0);
  const [vertices, setVertices] = useState(inputs
    ? inputs.vertices?.map(p => `${p.x ?? '?'} ${p.y ?? '?'}`).join('\n') ?? '' : '0 0\n60 0\n60 20\n20 20\n20 55\n0 55');
  const [apex, setApex] = useState(inputs ? editablePoint(inputs.apex) : xyz(25, 20, 70));
  const [origin, setOrigin] = useState(inputs ? editablePoint(inputs.plane_origin) : xyz(0, 0, 35));
  const [normal, setNormal] = useState(inputs ? editablePoint(inputs.plane_normal) : xyz(0, 0, 1));
  const [solution, setSolution] = useState<Solution | null>(null);
  const [revision, setRevision] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const polygonal = body === 'prism' || body === 'pyramid';

  function clear() {
    setSolution(null);
    setError('');
  }

  async function solve(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    clear();
    setBusy(true);
    try {
      const plane = operation === 'section' ? { origin, normal } : undefined;
      if (polygonal) {
        const coordinates = vertices.trim().split(/\r?\n/).filter(line => line.trim()).map(line => {
          const components = line.trim().split(/\s+/).map(Number);
          if (components.length !== 2 || components.some(value => !Number.isFinite(value) || Math.abs(value) > 1000)) {
            throw new Error('У кожному рядку введіть дві координати від −1000 до 1000, розділені пробілом.');
          }
          return xyz(components[0], components[1], baseZ);
        });
        if (coordinates.length < 3 || coordinates.length > 32) {
          throw new Error('Задайте від 3 до 32 вершин основи.');
        }
        setSolution(await solveGeometry({
          kind: 'poly-section', operation, scheme, vertices: coordinates, plane,
          ...(body === 'prism' ? { height } : { apex }),
        }));
      } else {
        setSolution(await solveGeometry({
          kind: 'round-section', operation, scheme, solid: body, origin: center, radius, plane,
          ...(body === 'sphere' ? {} : { height }),
        }));
      }
      setRevision(value => value + 1);
    } catch (error) {
      setError(error instanceof Error ? error.message : 'Не вдалося обчислити переріз.');
    } finally {
      setBusy(false);
    }
  }

  return <div className="workspace geometry-workspace">
    <aside>
      <h2>01 / Тіло та січна площина</h2>
      <form onSubmit={solve} onChange={clear}>
        <fieldset disabled={busy}>
          <label>Геометричне тіло
            <select aria-label="Геометричне тіло" required value={body} onChange={event => setBody(event.target.value as Body)}>
              {review && <option value="">Уточніть тіло</option>}
              <option value="cylinder">Круговий циліндр</option>
              <option value="cone">Круговий конус</option>
              <option value="sphere">Сфера</option>
              <option value="prism">Пряма багатокутна призма</option>
              <option value="pyramid">Багатокутна піраміда</option>
            </select>
          </label>
          <label>Побудова
            <select aria-label="Побудова" value={operation} onChange={event => setOperation(event.target.value as typeof operation)}>
              <option value="section">Переріз площиною</option>
              <option value="projection">Три вигляди тіла</option>
            </select>
          </label>
          <label>Схема проєктування
            <select value={scheme} onChange={event => setScheme(event.target.value as Scheme)}>
              <option value="first-angle">Перший кут</option>
              <option value="third-angle">Третій кут</option>
            </select>
          </label>
          {polygonal ? <>
            <label>Вершини основи по порядку, x y (мм)
              <textarea rows={6} required value={vertices} onChange={event => setVertices(event.target.value)}/>
            </label>
            <label>Висота площини основи z, мм
              <input type="number" min={-1000} max={1000} step="any" required
                value={Number.isNaN(baseZ) ? '' : baseZ} onChange={event => setBaseZ(event.target.valueAsNumber)}/>
            </label>
            {body === 'pyramid' && <Coordinates name="Вершина піраміди, мм" value={apex} onChange={setApex}/>}
          </> : <>
            <Coordinates name={body === 'sphere' ? 'Центр сфери, мм' : 'Центр основи, мм'} value={center} onChange={setCenter}/>
            <label>Радіус, мм
              <input type="number" min={0.001} max={1000} step="any" required
                value={Number.isNaN(radius) ? '' : radius} onChange={event => setRadius(event.target.valueAsNumber)}/>
            </label>
          </>}
          {body !== 'sphere' && body !== 'pyramid' && <label>Висота тіла, мм
            <input type="number" min={0.001} max={1000} step="any" required
              value={Number.isNaN(height) ? '' : height} onChange={event => setHeight(event.target.valueAsNumber)}/>
          </label>}
          {operation === 'section' && <>
            <Coordinates name="Точка площини, мм" value={origin} onChange={setOrigin}/>
            <Coordinates name="Нормаль площини" value={normal} onChange={setNormal}/>
          </>}
          <button type="submit">{busy ? 'Обчислюємо…' : review ? 'Підтвердити й розв’язати' :
            operation === 'section' ? 'Побудувати переріз' : 'Побудувати вигляди'}</button>
        </fieldset>
      </form>
      {error && <p role="alert" className="error">{error}</p>}
    </aside>
    <GeometryResult key={revision} solution={solution} initialMode={review ? 'auto' : 'step'}
      placeholder="Задайте тіло й площину. Креслення покаже три вигляди."/>
  </div>;
}
