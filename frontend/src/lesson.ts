export type Point = { x: number; y: number; z: number };
export const ORIGIN = { x: 420, y: 280 };
export const UNITS_PER_MM = 2.5;
export function projectPoint(point: Point) {
  return {
    x: ORIGIN.x - point.x * UNITS_PER_MM,
    frontY: ORIGIN.y - point.z * UNITS_PER_MM,
    horizontalY: ORIGIN.y + point.y * UNITS_PER_MM,
  };
}
export function nextStep(step: number, count: number) {
  return Math.min(step + 1, Math.max(0, count - 1));
}
export function previousStep(step: number) {
  return Math.max(0, step - 1);
}
export function fullResultStep(count: number) {
  return Math.max(0, count - 1);
}
export function clampZoom(value: number) {
  return Math.min(2, Math.max(0.5, Math.round(value * 100) / 100));
}
export function drawingViewBox(zoom: number) {
  const size = 560 / clampZoom(zoom);
  return `${280 - size / 2} ${280 - size / 2} ${size} ${size}`;
}
