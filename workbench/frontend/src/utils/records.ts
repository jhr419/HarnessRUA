export function record(value: unknown): Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : {};
}
export function text(value: unknown, fallback = ''): string {
  return typeof value === 'string' ? value : fallback;
}
export function numbers(value: unknown, length: number): number[] | null {
  return Array.isArray(value) && value.length === length && value.every(x => typeof x === 'number' && Number.isFinite(x)) ? value as number[] : null;
}
export function stringList(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string') : [];
}
export function assetUrl(uid: string, relative: string): string {
  return `/api/v2/episodes/${encodeURIComponent(uid)}/assets/${relative.split('/').map(encodeURIComponent).join('/')}`;
}
