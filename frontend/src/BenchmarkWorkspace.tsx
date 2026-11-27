import { useEffect, useState } from 'react';
import { GeometryResult, solveGeometry, type Solution } from './GeometryWorkspace.tsx';

type Benchmark = {
  id: string;
  title: string;
  statement: string;
  task: object;
  expected: { text: string };
  method: string[];
  source: { name: string; url: string } | null;
  reference_drawing: string | null;
};

export function BenchmarkWorkspace() {
  const [items, setItems] = useState<Benchmark[]>([]);
  const [selected, setSelected] = useState('');
  const [solution, setSolution] = useState<Solution | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const benchmark = items.find(item => item.id === selected);

  useEffect(() => {
    const controller = new AbortController();
    void fetch('/api/benchmarks', { signal: controller.signal }).then(async response => {
      if (!response.ok) throw new Error();
      const data: Benchmark[] = await response.json();
      setItems(data);
      setSelected(data[0]?.id ?? '');
    }).catch(() => {
      if (!controller.signal.aborted) setError('Не вдалося завантажити еталонні задачі.');
    });
    return () => controller.abort();
  }, []);

  async function solve(item: Benchmark) {
    setBusy(true);
    setError('');
    setSolution(null);
    try {
      setSolution(await solveGeometry(item.task));
    } catch (error) {
      setError(error instanceof Error ? error.message : 'Помилка розрахунку.');
    } finally {
      setBusy(false);
    }
  }

  return <div className="workspace geometry-workspace">
    <aside>
      <h2>Еталонні задачі</h2>
      <label>Оберіть задачу
        <select value={selected} disabled={busy || items.length === 0} onChange={event => {
          setSelected(event.target.value);
          setSolution(null);
          setError('');
        }}>
          {items.map(item => <option key={item.id} value={item.id}>{item.title}</option>)}
        </select>
      </label>
      {benchmark && <>
        <p>{benchmark.statement}</p>
        <h3>Очікуваний результат</h3>
        <p>{benchmark.expected.text}</p>
        <h3>Ручна побудова</h3>
        <ol>{benchmark.method.map(line => <li key={line}>{line}</li>)}</ol>
        {benchmark.source && <p><a href={benchmark.source.url} target="_blank" rel="noreferrer">{benchmark.source.name}</a></p>}
        {benchmark.reference_drawing && <p><a href={benchmark.reference_drawing}>Еталонне креслення</a></p>}
        <button type="button" disabled={busy} onClick={() => void solve(benchmark)}>Розв’язати еталон</button>
      </>}
      {error && <p role="alert" className="error">{error}</p>}
    </aside>
    <GeometryResult key={selected} solution={solution} placeholder="Запустіть розрахунок і порівняйте з еталоном."/>
  </div>;
}
