import { useEffect, useState, type FormEvent } from 'react';
import { GeometryResult, type Solution } from './GeometryWorkspace.tsx';

type Turn = { role: 'user' | 'assistant'; text: string };
type GraphResult = {
  scene: Solution;
  order: string[];
  outputs: Record<string, { kind: string; exact: unknown }>;
  checks: { kind: string; args: string[] }[];
};
type Example = { id: string; text: string; plan?: object; problem?: object; label?: string };

async function jsonRequest(url: string, body?: object) {
  const response = await fetch(url, body ? {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    signal: AbortSignal.timeout(60000),
  } : { signal: AbortSignal.timeout(10000) });
  const payload = await response.json();
  if (!response.ok) throw new Error(typeof payload.detail === 'string' ? payload.detail : 'Помилка перевірки запиту.');
  return payload;
}

function encode(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error('Не вдалося прочитати фото.'));
    reader.onload = () => resolve(String(reader.result).split(',', 2)[1]);
    reader.readAsDataURL(file);
  });
}

export function ConstructionChat() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [text, setText] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [confirm, setConfirm] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [graph, setGraph] = useState<object | null>(null);
  const [result, setResult] = useState<GraphResult | null>(null);
  const [examples, setExamples] = useState<Example[]>([]);
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    void jsonRequest('/api/construction/examples').then(setExamples).catch(() => {});
  }, []);

  async function runExample(example: Example) {
    setBusy(true);
    setError('');
    setResult(null);
    setGraph(null);
    setConfirm(false);
    try {
      const next = await jsonRequest(example.problem ? '/api/construction/goals/solve' : '/api/construction/execute',
        example.problem ?? example.plan);
      if (example.problem && next.status !== 'solved') throw new Error(next.message);
      setResult(example.problem ? next.result : next);
      setGraph(example.problem ? next.plan : example.plan ?? null);
      setRevision(n => n + 1);
      setTurns([{ role: 'user', text: example.text },
        { role: 'assistant', text: example.problem
          ? `Демонстрація планування: за вихідними об’єктами та метою рушій сам склав план із ${next.plan.nodes.length} операцій і виконав його. Проміжні побудови показано на кресленні.`
          : 'Демонстрація: рушій виконав граф операцій і перевірив задані обмеження.' }]);
    } catch (error) {
      setError(error instanceof Error ? error.message : 'Не вдалося виконати приклад.');
    } finally {
      setBusy(false);
    }
  }

  async function send(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!confirm || busy || (!text.trim() && !file)) return;
    setConfirm(false);
    setBusy(true);
    setError('');
    const next: Turn[] = [...turns, { role: 'user', text: text.trim() || 'Розв’яжи задачу на фото.' }].slice(-12) as Turn[];
    try {
      const reply = await jsonRequest('/api/construction/chat', {
        messages: next, confirm: true, previous_plan: graph,
        image: file ? { mime: file.type, base64: await encode(file) } : null,
      });
      setTurns([...next, { role: 'assistant', text: reply.message }]);
      setText('');
      setFile(null);
      if (reply.result) {
        setResult(reply.result);
        setGraph(reply.plan);
        setRevision(n => n + 1);
      }
    } catch (error) {
      setError(error instanceof Error ? error.message : 'Не вдалося отримати відповідь.');
    } finally {
      setBusy(false);
    }
  }

  return <div className="workspace geometry-workspace construction-chat">
    <aside>
      <h2>Чат із репетитором</h2>
      <p>Опишіть задачу своїми словами або додайте фото. Для перевірки без OpenAI оберіть один із графів нижче.</p>
      <div className="photo-examples">
        {examples.map((example, index) => <button type="button" key={example.id} className="secondary"
          disabled={busy} title={example.text} onClick={() => void runExample(example)}>{example.label ?? `Приклад ${index + 1}`}</button>)}
      </div>
      <div className="construction-turns" role="log" aria-label="Розмова">
        {turns.map((turn, index) => <div key={index}>
          <strong>{turn.role === 'user' ? 'Ви' : 'Репетитор'}</strong>
          <p>{turn.text}</p>
        </div>)}
      </div>
      <form onSubmit={send}>
        <fieldset disabled={busy}>
          <label>Ваше повідомлення
            <textarea rows={4} maxLength={5000} value={text} onChange={event => setText(event.target.value)}/>
          </label>
          <label>Додати фото завдання
            <input type="file" accept="image/jpeg,image/png,image/webp" onChange={event => {
              const next = event.target.files?.[0];
              event.target.value = '';
              if (!next) return;
              setConfirm(false);
              if (!['image/jpeg', 'image/png', 'image/webp'].includes(next.type) || !next.size || next.size > 8 * 1024 * 1024) {
                setFile(null);
                setError('Виберіть JPG, PNG або WEBP до 8 МіБ.');
                return;
              }
              setError('');
              setFile(next);
            }}/>
          </label>
          {file && <p>{file.name} <button type="button" className="secondary" onClick={() => {
            setFile(null);
            setConfirm(false);
          }}>Прибрати фото</button></p>}
          <label className="photo-consent"><input type="checkbox" checked={confirm}
            onChange={event => setConfirm(event.target.checked)}/>Підтверджую один запит до OpenAI</label>
          <button type="submit" disabled={!confirm || (!text.trim() && !file)}>{busy ? 'Плануємо…' : 'Надіслати'}</button>
        </fieldset>
      </form>
      {error && <p role="alert" className="error">{error}</p>}
      {result && <div>
        <h3>Точні результати</h3>
        <ul>{Object.entries(result.outputs).map(([id, output]) =>
          <li key={id}><strong>{id}</strong> · {JSON.stringify(output.exact)}</li>)}</ul>
        <p>Перевірено обмежень: {result.checks.length}</p>
        <details><summary>Граф операцій</summary>
          <p>{result.order.join(' → ')}</p><pre>{JSON.stringify(graph, null, 2)}</pre>
        </details>
      </div>}
    </aside>
    <GeometryResult key={revision} solution={result?.scene ?? null}
      placeholder="Після виконання плану тут з’явиться покрокове креслення."/>
  </div>;
}
