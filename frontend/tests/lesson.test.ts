import { test } from 'node:test';
import assert from 'node:assert/strict';
import { projectPoint, nextStep, previousStep, fullResultStep, clampZoom, drawingViewBox } from '../src/lesson.ts';

test('forward/backward traversal stays within lesson', () => {
  let step = 0;
  for (let i = 0; i < 10; i++) step = nextStep(step, 4);
  assert.equal(step, 3);
  for (let i = 0; i < 10; i++) step = previousStep(step);
  assert.equal(step, 0);
});
test('full result selects final construction', () => {
  assert.equal(fullResultStep(4), 3);
  assert.equal(fullResultStep(0), 0);
});
test('Monge projection uses x left, z up, y down at same scale', () => {
  assert.deepEqual(projectPoint({x:40,y:30,z:50}), {x:320,frontY:155,horizontalY:355});
  assert.deepEqual(projectPoint({x:0,y:0,z:0}), {x:420,frontY:280,horizontalY:280});
  assert.deepEqual(projectPoint({x:100,y:100,z:100}), {x:170,frontY:30,horizontalY:530});
});
test('zoom limits and viewBox', () => {
  assert.equal(clampZoom(5), 2);
  assert.equal(clampZoom(0), 0.5);
  assert.equal(drawingViewBox(1), '0 0 560 560');
  assert.equal(drawingViewBox(2), '140 140 280 280');
});
