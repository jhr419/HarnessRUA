import type { SyncedEventRecord } from '../types/protocol.ts';
import { numbers, record, text } from './records.ts';

export interface DetectionResult {
  cameraId: string | null;
  bbox: number[] | null;
  bboxSpace: 'pixels' | 'normalized_1000';
  worldXYZ: number[] | null;
  sizeMm: number[] | null;
  inWorkspace: boolean | null;
  label: string;
  stateId: string;
  toolName: string;
  eventIndex: number;
}
export interface IndexedEvent { event: SyncedEventRecord; sourceIndex: number }
export interface TimeSyncIndex {
  entries: IndexedEvent[];
  states: IndexedEvent[];
  llm: IndexedEvent[];
  positionsBySource: Map<number, number>;
  llmPositions: number[];
  statesAtPosition: Array<SyncedEventRecord | null>;
  detectionsAtPosition: DetectionResult[][];
}
export interface FrameContext {
  latestStateEvent: SyncedEventRecord | null;
  latestEventIndex: number | null;
  frameCluster: SyncedEventRecord[];
  frameClusterIndices: number[];
  detections: DetectionResult[];
  previousEventIndex: number | null;
  nextEventIndex: number | null;
  nextLlmEventIndex: number | null;
}

export function findActiveFrameIndex(currentTimeSec: number, fps: number, totalFrames: number): number {
  const total = Number.isFinite(totalFrames) ? Math.max(0, Math.floor(totalFrames)) : 0;
  if (total < 1 || !Number.isFinite(fps) || fps <= 0 || Number.isNaN(currentTimeSec)) return 0;
  if (currentTimeSec === Infinity) return total - 1;
  if (!Number.isFinite(currentTimeSec)) return 0;
  return Math.min(total - 1, Math.max(0, Math.round(currentTimeSec * fps)));
}

/** First entry after a frame; sorted copies never mutate producer event order. */
function upperBound(entries: IndexedEvent[], frame: number): number {
  let low = 0, high = entries.length;
  while (low < high) {
    const mid = (low + high) >>> 1;
    if (entries[mid].event.video_frame_idx <= frame) low = mid + 1;
    else high = mid;
  }
  return low;
}
function lowerBound(entries: IndexedEvent[], frame: number): number {
  let low = 0, high = entries.length;
  while (low < high) {
    const mid = (low + high) >>> 1;
    if (entries[mid].event.video_frame_idx < frame) low = mid + 1;
    else high = mid;
  }
  return low;
}
export function createTimeSyncIndex(events: SyncedEventRecord[]): TimeSyncIndex {
  const entries = events.map((event, sourceIndex) => ({ event, sourceIndex }))
    .filter(item => Number.isFinite(item.event.video_frame_idx) && item.event.video_frame_idx >= 0)
    .sort((a, b) => a.event.video_frame_idx - b.event.video_frame_idx || a.event.event_index - b.event.event_index || a.sourceIndex - b.sourceIndex);
  const positionsBySource = new Map<number, number>();
  const llmPositions: number[] = [];
  const statesAtPosition: Array<SyncedEventRecord | null> = [];
  const detectionsAtPosition: DetectionResult[][] = [];
  const detections = new Map<string, DetectionResult>();
  let latestState: SyncedEventRecord | null = null, fallbackCamera = '';
  for (let position = 0; position < entries.length; position++) {
    const { event, sourceIndex } = entries[position];
    positionsBySource.set(sourceIndex, position);
    if (event.type === 'LLMCallEvent') llmPositions.push(position);
    if (event.type === 'StateEnterEvent') {
      latestState = event;
      fallbackCamera = text(record(event.snapshot).active_camera, fallbackCamera);
    }
    if (event.type === 'ToolEvent' || event.type === 'ToolResultEvent') {
      const preceding = entries[position - 1]?.event;
      const enriched = !event.call && preceding?.type === 'ToolCallEvent' ? { ...event, call: preceding.call } : event;
      mergeDetection(enriched, detections, fallbackCamera);
    }
    statesAtPosition.push(latestState);
    detectionsAtPosition.push([...detections.values()]);
  }
  return { entries, states: entries.filter(x => x.event.type === 'StateEnterEvent'),
    llm: entries.filter(x => x.event.type === 'LLMCallEvent'), positionsBySource, llmPositions,
    statesAtPosition, detectionsAtPosition };
}

function parseBox(value: unknown): number[] | null {
  const array = numbers(value, 4);
  if (array) return array;
  const box = record(value);
  return numbers([box.u1, box.v1, box.u2, box.v2], 4);
}

/** Recognize output structure, never concrete tool/state/camera names. */
function mergeDetection(event: SyncedEventRecord, previous: Map<string, DetectionResult>, fallbackCamera: string): void {
  const call = record(event.call), args = record(call.arguments), result = record(event.result);
  if (result.ok === false) return;
  const data = Object.keys(record(result.data)).length ? record(result.data) : result;
  const normalized = parseBox(data.bbox_1000);
  const bbox = normalized || parseBox(data.bbox) || parseBox(args.bbox);
  const worldXYZ = numbers(data.world_xyz, 3) || numbers(record(data.pose_world).xyz, 3);
  const sizeMeters = numbers(data.size_xyz, 3);
  const sizeMm = numbers(data.size_mm, 3) || (sizeMeters ? sizeMeters.map(x => x * 1000) : null);
  if (!bbox && !worldXYZ && !sizeMm) return;
  const cameraId = text(data.camera_id) || text(data.source_camera) || text(args.camera_id) || fallbackCamera || null;
  const key = cameraId || '';
  const old = previous.get(key);
  // A fresh 2D observation invalidates the previous 3D projection until updated.
  const isNewObservation = !!bbox && !worldXYZ && !sizeMm;
  previous.set(key, {
    cameraId, bbox: bbox || old?.bbox || null,
    bboxSpace: normalized ? 'normalized_1000' : bbox ? 'pixels' : old?.bboxSpace || 'pixels',
    worldXYZ: worldXYZ || (!isNewObservation ? old?.worldXYZ : null) || null,
    sizeMm: sizeMm || (!isNewObservation ? old?.sizeMm : null) || null,
    inWorkspace: typeof data.in_workspace === 'boolean' ? data.in_workspace : !isNewObservation ? old?.inWorkspace ?? null : null,
    label: text(data.label) || text(args.label) || text(args.target_desc) || text(record(data.bbox).label) || old?.label || '',
    stateId: text(event.state_id), toolName: text(call.name), eventIndex: event.event_index,
  });
}

export function getContextFromIndex(index: TimeSyncIndex, frameIdx: number, selectedEventIndex: number | null = null): FrameContext {
  const frame = Number.isFinite(frameIdx) ? Math.max(0, Math.floor(frameIdx)) : 0;
  const { entries } = index;
  const first = lowerBound(entries, frame), after = upperBound(entries, frame);
  const candidate = selectedEventIndex === null ? -1 : index.positionsBySource.get(selectedEventIndex) ?? -1;
  const selectedPosition = candidate >= 0 && entries[candidate].event.video_frame_idx === frame ? candidate : -1;
  const stop = selectedPosition >= 0 ? selectedPosition + 1 : after;
  const latestStateEvent = index.statesAtPosition[stop - 1] || null;
  const detections = index.detectionsAtPosition[stop - 1] || [];
  const previous = selectedPosition >= 0 ? selectedPosition - 1 : first - 1;
  const next = selectedPosition >= 0 ? selectedPosition + 1 : after;
  let llmLow = 0, llmHigh = index.llmPositions.length;
  while (llmLow < llmHigh) {
    const mid = (llmLow + llmHigh) >>> 1;
    if (index.llmPositions[mid] < next) llmLow = mid + 1;
    else llmHigh = mid;
  }
  const nextLlm = entries[index.llmPositions[llmLow]];
  return {
    latestStateEvent, latestEventIndex: stop > 0 ? entries[stop - 1].sourceIndex : null,
    frameCluster: entries.slice(first, after).map(x => x.event),
    frameClusterIndices: entries.slice(first, after).map(x => x.sourceIndex),
    detections: detections.slice(),
    previousEventIndex: previous >= 0 ? entries[previous].sourceIndex : null,
    nextEventIndex: next < entries.length ? entries[next].sourceIndex : null,
    nextLlmEventIndex: nextLlm?.sourceIndex ?? null,
  };
}

export function getEventsAtOrBeforeFrame(events: SyncedEventRecord[], frameIdx: number, selectedEventIndex: number | null = null): FrameContext {
  return getContextFromIndex(createTimeSyncIndex(events), frameIdx, selectedEventIndex);
}
