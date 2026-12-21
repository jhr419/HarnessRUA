import type { SyncedEventRecord } from '../types/protocol.ts';
import { numbers, record, text } from './records.ts';

export function sortedEvents(events: SyncedEventRecord[]) {
  return events.map((event, index) => ({ event, index })).sort((a, b) => a.event.event_index - b.event.event_index || a.index - b.index);
}
export function toolFailure(event: SyncedEventRecord): { code: string; message: string } | null {
  const result = record(event.result);
  if (result.ok !== false) return null;
  return { code: text(result.error) || text(record(result.error).code) || 'ERROR',
    message: text(result.message) || text(record(result.error).message) };
}
export function nearestLlmIndex(events: SyncedEventRecord[], frame: number, selected: number | null): number | null {
  const anchor = selected === null ? null : events[selected];
  let found: { index: number; frame: number; order: number } | null = null;
  events.forEach((event, index) => {
    if (event.type !== 'LLMCallEvent' || event.video_frame_idx > frame) return;
    if (anchor && event.video_frame_idx === frame && event.event_index > anchor.event_index) return;
    if (!found || event.video_frame_idx > found.frame || event.video_frame_idx === found.frame && event.event_index > found.order)
      found = { index, frame: event.video_frame_idx, order: event.event_index };
  });
  return found ? (found as { index: number }).index : null;
}
export interface PromptBlock { kind: 'text' | 'json' | 'spatial' | 'feedback'; title: string; content: unknown }
export function promptBlocks(content: unknown): PromptBlock[] {
  if (Array.isArray(content)) return content.flatMap(part => {
    const value = record(part);
    return typeof value.text === 'string' ? promptBlocks(value.text) : value.type === 'image_url' || value.type === 'input_image' ? [] : promptBlocks(part);
  });
  if (typeof content !== 'string') return [{ kind: 'json', title: 'JSON Context', content }];
  try { return [{ kind: 'json', title: 'JSON Context', content: JSON.parse(content) }]; } catch { /* preserve original text */ }
  const lines = content.split(/(?=\[Arm Spatial Summary\]|Recovery feedback\s*:?)/i);
  return lines.filter(line => line.trim()).map(line => ({ kind: /^\[Arm Spatial Summary\]/i.test(line) ? 'spatial' : /^Recovery feedback/i.test(line) ? 'feedback' : 'text',
    title: /^\[Arm Spatial Summary\]/i.test(line) ? 'Arm Spatial Summary' : /^Recovery feedback/i.test(line) ? 'Recovery feedback' : 'User Content', content: line }));
}
export function worldSnapshot(snapshot: unknown): Record<string, unknown> {
  const value = record(snapshot);
  return Object.keys(record(value.world)).length ? record(value.world) : value;
}
export function objectRows(world: Record<string, unknown>) {
  const value = world.objects;
  const entries = Array.isArray(value) ? value.map((item, index) => [String(index), item] as const) : Object.entries(record(value));
  return entries.map(([key, item]) => {
    const object = record(item);
    return { id: text(object.object_id, key), label: text(object.label), xyz: numbers(object.xyz_world, 3) || numbers(record(object.pose_world).xyz, 3) || numbers(object.xyz, 3),
      size: numbers(object.size_xyz, 3), status: text(object.status) };
  });
}
export function parseJsonText(value: unknown): unknown {
  if (typeof value !== 'string') return value;
  try { return JSON.parse(value); } catch { return value; }
}
