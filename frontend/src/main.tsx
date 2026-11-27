import React, { useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';
import { GeometryWorkspace } from './GeometryWorkspace.tsx';
import { PhotoWorkspace } from './PhotoWorkspace.tsx';
import { SolidWorkspace } from './SolidWorkspace.tsx';
import { BenchmarkWorkspace } from './BenchmarkWorkspace.tsx';
import { ConstructionChat } from './ConstructionChat.tsx';
import { projectPoint, nextStep, previousStep, fullResultStep, clampZoom, drawingViewBox, type Point } from './lesson.ts';

type Solution = { title: string; convention: string; point: Point; steps: { title: string; explanation: string }[] };

export function App() {
  const [mode, setMode] = useState<'lesson' | 'geometry' | 'photo' | 'solids' | 'benchmarks' | 'chat'>('lesson');
  const [point, setPoint] = useState<Point>({ x: 40, y: 30, z: 50 });
  const [solution, setSolution] = useState<Solution | null>(null);
  const [step, setStep] = useState(0);
  const [zoom, setZoom] = useState(1);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  async function solve(event: React.FormEvent) {
    event.preventDefault(); setBusy(true); setError('');
    try {
      const response = await fetch('/api/solve/point', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(point), signal: AbortSignal.timeout(10000) });
      if (!response.ok) throw new Error('Перевірте координати: від 0 до 100 мм.');
      setSolution(await response.json()); setStep(0); setZoom(1);
    } catch (e) { setError(e instanceof Error ? e.message : 'Не вдалося отримати відповідь.'); }
    finally { setBusy(false); }
  }
  const p = solution?.point;
  const projected = projectPoint(p ?? { x: 40, y: 30, z: 50 });
  const px = projected.x;
  return <main>
    <header><span className="logo">EG<span>↗</span></span><span>Інженерна графіка · Навчальна лабораторія</span><span className="badge">Навчальна версія</span></header>
    <section className="intro"><p className="eyebrow">ВІД КООРДИНАТ ДО КРЕСЛЕННЯ</p><h1>Зрозумійте кожну<br/><em>лінію побудови.</em></h1><p>Розв’язуйте задачі з нарисної геометрії та досліджуйте креслення крок за кроком.</p></section>
    <nav className="lesson-switch" aria-label="Розділ застосунку">
      <button type="button" className={mode === 'lesson' ? '' : 'secondary'} aria-pressed={mode === 'lesson'}
        onClick={() => setMode('lesson')}>Урок Монжа</button>
      <button type="button" className={mode === 'geometry' ? '' : 'secondary'} aria-pressed={mode === 'geometry'}
        onClick={() => setMode('geometry')}>Геометричні задачі</button>
      <button type="button" className={mode === 'photo' ? '' : 'secondary'} aria-pressed={mode === 'photo'}
        onClick={() => setMode('photo')}>Розв’язати з фотографії</button>
      <button type="button" className={mode === 'solids' ? '' : 'secondary'} aria-pressed={mode === 'solids'}
        onClick={() => setMode('solids')}>Тіла й перерізи</button>
      <button type="button" className={mode === 'benchmarks' ? '' : 'secondary'} aria-pressed={mode === 'benchmarks'}
        onClick={() => setMode('benchmarks')}>Еталонні задачі</button>
      <button type="button" className={mode === 'chat' ? '' : 'secondary'} aria-pressed={mode === 'chat'}
        onClick={() => setMode('chat')}>Чат із репетитором</button>
    </nav>
    {mode === 'chat' ? <ConstructionChat/> : mode === 'benchmarks' ? <BenchmarkWorkspace/> : mode === 'photo' ? <PhotoWorkspace/> : mode === 'solids' ? <SolidWorkspace/> : mode === 'geometry' ? <GeometryWorkspace/> : <div className="workspace"><aside><h2>01 / Умова задачі</h2><p>Побудуйте горизонтальну та фронтальну проєкції точки A за її координатами.</p><form onSubmit={solve}><div className="coordinates">{(['x', 'y', 'z'] as const).map(axis => <label key={axis}>{axis.toUpperCase()}, мм<input type="number" min="0" max="100" step="any" required value={point[axis]} onChange={e => setPoint({ ...point, [axis]: Number(e.target.value) })}/></label>)}</div><button disabled={busy}>{busy ? 'Будуємо…' : 'Почати побудову →'}</button></form><p role="alert" className="error">{error}</p><div className="note">Навчальний приклад: епюр Монжа, перший октант. Алгоритмічна побудова без генеративної моделі.</div></aside>
    <section className="drawing"><div className="drawing-heading"><h2>02 / Креслення</h2><span>2,5 SVG-од./мм · одиниці: мм</span></div><div className="zoom-controls" aria-label="Масштаб креслення"><button type="button" onClick={() => setZoom(clampZoom(zoom - 0.25))} disabled={zoom <= 0.5} aria-label="Зменшити масштаб">−</button><output aria-live="polite">{Math.round(zoom * 100)}%</output><button type="button" onClick={() => setZoom(clampZoom(zoom + 0.25))} disabled={zoom >= 2} aria-label="Збільшити масштаб">+</button><button type="button" className="secondary" onClick={() => setZoom(1)}>Скинути масштаб</button></div><svg viewBox={drawingViewBox(zoom)} role="img" aria-label="Покрокове комплексне креслення точки A"><defs><pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse"><path d="M 20 0 L 0 0 0 20" fill="none" stroke="#dce5e9" strokeWidth="0.6"/></pattern></defs><rect width="560" height="560" fill="url(#grid)"/><line x1="35" y1="280" x2="520" y2="280" stroke="#355363"/><text x="40" y="266">x₁₂</text><circle cx="420" cy="280" r="3"/><text x="430" y="300">O</text><text x="490" y="48">Π₂</text><text x="490" y="520">Π₁</text>{p && <g>{step >= 1 && <><line x1={px} y1="15" x2={px} y2="545" stroke="#91a8b3" strokeDasharray="6 6"/><text x={(px + 420) / 2} y="274">x</text></>}{step >= 2 && <><line x1={px} y1="280" x2={px} y2={projected.frontY} stroke="#087e8b" strokeWidth="2"/><circle cx={px} cy={projected.frontY} r="5" fill="#087e8b"/><text x={px + 10} y={projected.frontY - 10}>A₂</text></>}{step >= 3 && <><line x1={px} y1="280" x2={px} y2={projected.horizontalY} stroke="#e27839" strokeWidth="2"/><circle cx={px} cy={projected.horizontalY} r="5" fill="#e27839"/><text x={px + 10} y={projected.horizontalY + 20}>A₁</text></>}</g>}</svg><div className="steps">{solution ? <><p className="eyebrow">КРОК {step + 1} ІЗ {solution.steps.length}</p><h3>{solution.steps[step].title}</h3><p aria-live="polite">{solution.steps[step].explanation}</p><div className="navigation"><button className="secondary" disabled={step === 0} onClick={() => setStep(previousStep(step))}>← Назад</button><button disabled={step === solution.steps.length - 1} onClick={() => setStep(nextStep(step, solution.steps.length))}>Наступний крок →</button></div><button className="full-result secondary" onClick={() => setStep(fullResultStep(solution.steps.length))}>Показати повний результат</button></> : <p>Введіть координати та почніть побудову, щоб переглянути пояснення.</p>}</div></section></div>}<footer>Engineering Graphics AI Tutor · Початкова версія / 2026</footer>
  </main>;
}

createRoot(document.getElementById('root')!).render(<React.StrictMode><App/></React.StrictMode>);
