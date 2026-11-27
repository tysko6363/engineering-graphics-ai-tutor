import { useEffect, useRef, useState, type PointerEvent } from 'react';
import { GeometryWorkspace, type Kind, type PhotoInputs } from './GeometryWorkspace.tsx';
import { SolidWorkspace } from './SolidWorkspace.tsx';

type PhotoKind = Kind | 'round-section' | 'poly-section';
type Crop = [number, number, number, number];

const allowedTypes = ['image/jpeg', 'image/png', 'image/webp'];
const maxBytes = 8 * 1024 * 1024;
const languages = {
  uk: 'Українська', pl: 'Польська', mixed: 'Кілька мов', other: 'Інша', unknown: 'Не визначено',
};

type Analysis = {
  source: 'photo' | 'demo';
  status: 'ready' | 'needs-clarification' | 'unsupported';
  clarifications: string[];
  selection_required?: boolean;
  candidate_task?: Record<string, unknown> | null;
  recognition: {
    kind: PhotoKind | 'unsupported' | 'unclear';
    language: keyof typeof languages;
    transcription: string;
    summary_uk: string;
    known_dimensions: string[];
    objects_and_labels: string[];
    requested: string[];
    inputs: PhotoInputs;
    source_views?: string[] | null;
    available_variants?: number[] | null;
    selected_variant?: number | null;
    variant_evidence?: string | null;
  };
};

function DetailsList({ title, entries }: { title: string; entries: string[] }) {
  return entries.length > 0 && <div>
    <h3>{title}</h3>
    <ul>{entries.map((entry, index) => <li key={index}>{entry}</li>)}</ul>
  </div>;
}

function PhotoCrop({ preview, crop, onCrop }: { preview: string; crop: Crop | null; onCrop: (crop: Crop | null) => void }) {
  const start = useRef<[number, number] | null>(null);
  function position(event: PointerEvent<HTMLDivElement>): [number, number] {
    const bounds = event.currentTarget.getBoundingClientRect();
    const normalize = (value: number) => Math.round(Math.max(0, Math.min(1, value)) * 1000);
    return [normalize((event.clientX - bounds.left) / bounds.width), normalize((event.clientY - bounds.top) / bounds.height)];
  }
  return <>
    <div className={crop ? 'photo-crop photo-crop-active' : 'photo-crop'}
      onPointerDown={event => {
        if (!crop || !event.isPrimary || event.button !== 0) return;
        event.currentTarget.setPointerCapture(event.pointerId);
        start.current = position(event);
      }}
      onPointerMove={event => {
        if (!start.current || !event.currentTarget.hasPointerCapture(event.pointerId)) return;
        const [x, y] = position(event);
        const [a, b] = start.current;
        if (x !== a && y !== b) onCrop([Math.min(x, a), Math.min(y, b), Math.max(x, a), Math.max(y, b)]);
      }}
      onLostPointerCapture={() => { start.current = null; }}>
      <img className="photo-preview" src={preview} draggable={false} alt="Попередній перегляд завдання"/>
      {crop && <div className="photo-crop-box" style={{
        left: `${crop[0] / 10}%`, top: `${crop[1] / 10}%`,
        width: `${(crop[2] - crop[0]) / 10}%`, height: `${(crop[3] - crop[1]) / 10}%`,
      }}/>}
    </div>
    <button type="button" className="secondary" onClick={() => onCrop(crop ? null : [0, 0, 1000, 1000])}>
      {crop ? 'Використати все фото' : 'Виділити ділянку'}
    </button>
    {crop && <fieldset className="photo-crop-fields">
      <legend>Межі виділення, % від лівого або верхнього краю</legend>
      {(['Ліва межа', 'Верхня межа', 'Права межа', 'Нижня межа']).map((label, index) =>
        <label key={label}>{label}
          <input type="number" min={0} max={100} step={0.1} value={crop[index] / 10} onChange={event => {
            const value = event.target.valueAsNumber;
            if (!Number.isFinite(value) || value < 0 || value > 100) return;
            const next: Crop = [...crop];
            next[index] = Math.round(value * 10);
            onCrop(next);
          }}/>
        </label>)}
    </fieldset>}
  </>;
}

export function PhotoWorkspace() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState('');
  const [busy, setBusy] = useState<'photo' | 'demo' | null>(null);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [error, setError] = useState('');
  const [manualKind, setManualKind] = useState<PhotoKind | ''>('');
  const [variant, setVariant] = useState('');
  const [crop, setCrop] = useState<Crop | null>(null);
  const [confirmed, setConfirmed] = useState(false);
  const [config, setConfig] = useState<{ key_configured: boolean; model: string | null } | null>(null);
  const pending = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!file) {
      setPreview('');
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  useEffect(() => () => pending.current?.abort(), []);
  useEffect(() => {
    const controller = new AbortController();
    void fetch('/api/photo/config', { signal: controller.signal }).then(async response => {
      if (response.ok) setConfig(await response.json());
    }).catch(() => {});
    return () => controller.abort();
  }, []);

  function selectFile(next: File | null) {
    pending.current?.abort();
    pending.current = null;
    setBusy(null);
    setAnalysis(null);
    setManualKind('');
    setError('');
    setFile(null);
    setCrop(null);
    setVariant('');
    setConfirmed(false);
    if (!next) return;
    if (!allowedTypes.includes(next.type)) setError('Виберіть фото у форматі JPG, PNG або WEBP.');
    else if (!next.size || next.size > maxBytes) setError('Розмір фото має бути більшим за 0 і не перевищувати 8 МіБ.');
    else setFile(next);
  }

  async function request(source: 'photo' | 'demo', group?: 'a' | 'b' | 'c') {
    if (pending.current || (source === 'photo' && (!file || !confirmed))) return;
    const params = new URLSearchParams();
    if (source === 'photo') {
      if (variant && (!/^\d{1,4}$/.test(variant) || Number(variant) < 1)) {
        setError('Вкажіть цілий номер варіанта від 1 до 9999.');
        return;
      }
      if (crop && (crop[0] >= crop[2] || crop[1] >= crop[3])) {
        setError('Ліва й верхня межі мають передувати правій і нижній.');
        return;
      }
      if (variant) params.set('variant', variant);
      if (crop) params.set('crop', crop.join(','));
      params.set('confirm', 'true');
      setConfirmed(false);
    }
    const controller = new AbortController();
    pending.current = controller;
    setAnalysis(null);
    setManualKind('');
    setError('');
    setBusy(source);
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(60000)]);
    try {
      const response = source === 'photo' && file
        ? await fetch(`/api/photo/analyze${params.size ? `?${params}` : ''}`, {
          method: 'POST', headers: { 'Content-Type': file.type }, body: file, signal,
        })
        : await fetch(`/api/photo/demo/${group}`, { signal });
      if (!response.ok) {
        const body = await response.json().catch(() => null);
        throw new Error(`HTTP ${response.status} · ${typeof body?.detail === 'string' ? body.detail : 'Сервер не зміг обробити запит.'}`);
      }
      const result: Analysis = await response.json();
      if (pending.current === controller) setAnalysis(result);
    } catch (error) {
      if (pending.current !== controller) return;
      setError(error instanceof DOMException && error.name === 'TimeoutError'
        ? 'Час очікування вичерпано. Спробуйте ще раз.'
        : error instanceof Error ? error.message : 'Не вдалося обробити запит.');
    } finally {
      if (pending.current === controller) {
        pending.current = null;
        setBusy(null);
      }
    }
  }

  const recognition = analysis?.recognition;
  const kind = recognition?.kind === 'unclear' ? manualKind : recognition?.kind;
  return <section aria-label="Розв’язати з фотографії">
    <div className="photo-panel">
      <h2>Фото умови</h2>
      <label>Завантажити фото (JPG, PNG, WEBP · до 8 МіБ)
        <input type="file" accept={allowedTypes.join(',')}
          onChange={event => {
            selectFile(event.target.files?.[0] ?? null);
            event.target.value = '';
          }}/>
      </label>
      {file && preview && <>
        <PhotoCrop preview={preview} crop={crop} onCrop={value => {
          if (busy === 'photo') return;
          setCrop(value);
          setConfirmed(false);
          setAnalysis(null);
        }}/>
        <p>{file.name}</p>
        <label>Номер варіанта (за потреби)
          <input type="number" min={1} max={9999} step={1} disabled={busy === 'photo'} value={variant}
            onChange={event => { setVariant(event.target.value); setConfirmed(false); setAnalysis(null); }}/>
        </label>
      </>}
      <p>Для аналізу до OpenAI надсилається виділена ділянка або все фото, якщо ділянку не вибрано. Для таблиці залиште в кадрі умову, заголовки стовпців і потрібний рядок.</p>
      {config && <p>OpenAI · {config.model ?? 'Некоректна конфігурація моделі'} · {config.key_configured ? 'Ключ налаштовано' : 'Ключ відсутній'}</p>}
      <label className="photo-consent">
        <input type="checkbox" checked={confirmed} disabled={!file || busy !== null}
          onChange={event => setConfirmed(event.target.checked)}/>
        Підтверджую один платний запит із фото до OpenAI
      </label>
      <button type="button" disabled={!file || !confirmed || busy !== null} onClick={() => void request('photo')}>Аналізувати фото</button>
      <h3>Демонстрація без API-ключа</h3>
      <p>Приклади відкривають збережену умову для перевірки та розрахунку.</p>
      <div className="photo-examples">
        <button type="button" className="secondary" disabled={busy !== null} onClick={() => void request('demo', 'a')}>A · Відрізок</button>
        <button type="button" className="secondary" disabled={busy !== null} onClick={() => void request('demo', 'b')}>B · Пряма й площина</button>
        <button type="button" className="secondary" disabled={busy !== null} onClick={() => void request('demo', 'c')}>C · Переріз</button>
      </div>
      {busy && <div className="photo-progress" role="status">
        <progress aria-label={busy === 'photo' ? 'Аналіз фото' : 'Завантаження прикладу'}/>
        <span>{busy === 'photo' ? 'Завантажуємо й аналізуємо фото…' : 'Завантажуємо приклад…'}</span>
      </div>}
      {error && <p role="alert" className="error">{error}</p>}
    </div>
    {analysis && recognition && <>
      <div className="photo-panel">
        <p className="eyebrow">{analysis.source === 'demo' ? 'Демонстраційні дані' : 'Розпізнано з фотографії'}</p>
        <h2>Умова для перевірки</h2>
        <p>{recognition.summary_uk}</p>
        {recognition.selected_variant != null && <p>Варіант №{recognition.selected_variant} · {recognition.variant_evidence}</p>}
        {analysis.selection_required && recognition.available_variants?.length ? <div className="photo-examples">
          {[...new Set(recognition.available_variants)].filter(n => Number.isInteger(n) && n >= 1 && n <= 9999).slice(0, 40).map(n =>
            <button type="button" className="secondary" key={n} onClick={() => {
              setVariant(String(n));
              setAnalysis(null);
            }}>Варіант №{n}</button>)}
        </div> : null}
        {analysis.source === 'photo' && <details>
          <summary>Текст з фото · {languages[recognition.language]}</summary>
          <p className="photo-transcription">{recognition.transcription}</p>
        </details>}
        <DetailsList title="Відомі розміри" entries={recognition.known_dimensions}/>
        <DetailsList title="Об’єкти та позначення" entries={recognition.objects_and_labels}/>
        <DetailsList title="Вигляди на вихідному рисунку" entries={recognition.source_views ?? []}/>
        <DetailsList title="Що потрібно знайти" entries={recognition.requested}/>
        {analysis.status === 'unsupported' && <p role="status"><strong>Тип задачі поки не підтримується</strong></p>}
        <DetailsList title="Що потрібно уточнити" entries={analysis.clarifications}/>
        <details>
          <summary>Діагностика розпізнавання</summary>
          <p>Тип задачі: <code>{recognition.kind}</code> · Стан: <code>{analysis.status}</code></p>
          <p>Параметри з фото до перевірки:</p>
          <pre>{JSON.stringify(analysis.candidate_task ?? recognition.inputs, null, 2)}</pre>
        </details>
        {recognition.kind === 'unclear' && !analysis.selection_required && <label>Уточніть тип задачі
          <select value={manualKind} onChange={event => setManualKind(event.target.value as PhotoKind | '')}>
            <option value="">Оберіть підтримуваний тип</option>
            <option value="point">Проєкції точки</option>
            <option value="segment">Проєкції відрізка</option>
            <option value="line-plane">Перетин прямої з площиною</option>
            <option value="section">Переріз багатогранника</option>
            <option value="round-section">Кругле тіло</option>
            <option value="poly-section">Призма або піраміда з багатокутною основою</option>
          </select>
        </label>}
      </div>
      {kind && kind !== 'unsupported' && !analysis.selection_required &&
        (kind === 'round-section' || kind === 'poly-section'
          ? <SolidWorkspace key={kind} review={{ kind, inputs: recognition.inputs }}/>
          : <GeometryWorkspace key={kind} review={{ kind, inputs: recognition.inputs }}/>)}
    </>}
  </section>;
}
