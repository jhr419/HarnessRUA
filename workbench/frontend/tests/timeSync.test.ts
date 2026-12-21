import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createTimeSyncIndex, findActiveFrameIndex, getEventsAtOrBeforeFrame, getContextFromIndex } from '../src/utils/timeSync.ts';
import { mapDetectionToVideo } from '../src/utils/overlay.ts';
import type { SyncedEventRecord } from '../src/types/protocol.ts';
import type { DetectionResult } from '../src/utils/timeSync.ts';

function event(index: number, frame: number, fields: Record<string, unknown> = {}): SyncedEventRecord {
  return { event_index: index, video_frame_idx: frame, type: 'ToolEvent', wall_clock_s: index, sim_time_s: frame / 20,
    resolved_image_urls: [], pruned_from_llm_context: false, ...fields };
}
const box: DetectionResult = { cameraId: 'camera_b', bbox: [100, 200, 500, 800], bboxSpace: 'normalized_1000',
  worldXYZ: null, sizeMm: null, inWorkspace: null, label: 'fixture', stateId: 'fixture_state', toolName: 'fixture_tool', eventIndex: 0 };

test('frame quantization clamps empty, nonfinite, negative, first and last frames', () => {
  assert.equal(findActiveFrameIndex(0, 20, 0), 0);
  assert.equal(findActiveFrameIndex(NaN, 20, 10), 0);
  assert.equal(findActiveFrameIndex(1, 0, 10), 0);
  assert.equal(findActiveFrameIndex(1, Infinity, 10), 0);
  assert.equal(findActiveFrameIndex(1, 20, NaN), 0);
  assert.equal(findActiveFrameIndex(-5, 20, 10), 0);
  assert.equal(findActiveFrameIndex(-Infinity, 20, 10), 0);
  assert.equal(findActiveFrameIndex(Infinity, 20, 10), 9);
  assert.equal(findActiveFrameIndex(.024, 20, 10), 0);
  assert.equal(findActiveFrameIndex(.025, 20, 10), 1);
  assert.equal(findActiveFrameIndex(100, 20, 10), 9);
});

test('empty events have safe null navigation and no fake state', () => {
  const sync = getEventsAtOrBeforeFrame([], 20);
  assert.equal(sync.latestStateEvent, null);
  assert.equal(sync.previousEventIndex, null);
  assert.equal(sync.nextEventIndex, null);
  assert.equal(sync.nextLlmEventIndex, null);
  assert.deepEqual(sync.frameCluster, []);
});

test('latest snapshot and complete thinking cluster coexist on a single frame', () => {
  const events = [event(0, 0, { type: 'StateEnterEvent', state_id: 'custom_initial', snapshot: { value: 1 } }),
    event(1, 3, { type: 'StateEnterEvent', state_id: 'custom_thinking', snapshot: { value: 2 } }),
    event(2, 3, { type: 'LLMCallEvent', purpose: 'custom_purpose' }), event(3, 3), event(4, 8)];
  const sync = getEventsAtOrBeforeFrame(events, 3);
  assert.equal(sync.latestStateEvent?.state_id, 'custom_thinking');
  assert.deepEqual(sync.frameClusterIndices, [1, 2, 3]);
  assert.equal(sync.previousEventIndex, 0);
  assert.equal(sync.nextEventIndex, 4);
  assert.equal(sync.nextLlmEventIndex, null);
});

test('selecting within a same-frame cluster preserves event-order snapshot and navigation', () => {
  const events = [event(0, 1, { type: 'StateEnterEvent', state_id: 'alpha' }),
    event(1, 1, { type: 'LLMCallEvent' }), event(2, 1, { type: 'StateEnterEvent', state_id: 'beta' }), event(3, 5)];
  const sync = getEventsAtOrBeforeFrame(events, 1, 0);
  assert.equal(sync.latestStateEvent?.state_id, 'alpha');
  assert.equal(sync.previousEventIndex, null);
  assert.equal(sync.nextEventIndex, 1);
  assert.equal(sync.nextLlmEventIndex, 1);
  assert.equal(getEventsAtOrBeforeFrame(events, 1, 2).previousEventIndex, 1);
  assert.equal(getEventsAtOrBeforeFrame(events, 1).latestStateEvent?.state_id, 'beta');
});

test('gaps do not fabricate clusters, but keep the preceding state and future LLM', () => {
  const events = [event(0, 2, { type: 'StateEnterEvent', state_id: 'custom' }), event(1, 5), event(2, 9, { type: 'LLMCallEvent' })];
  const sync = getEventsAtOrBeforeFrame(events, 7);
  assert.equal(sync.latestStateEvent?.state_id, 'custom');
  assert.deepEqual(sync.frameCluster, []);
  assert.equal(sync.previousEventIndex, 1);
  assert.equal(sync.nextEventIndex, 2);
  assert.equal(sync.nextLlmEventIndex, 2);
  const before = getEventsAtOrBeforeFrame(events, 0);
  assert.equal(before.latestStateEvent, null);
  assert.equal(before.nextEventIndex, 0);
  const last = getEventsAtOrBeforeFrame(events, 100);
  assert.equal(last.nextEventIndex, null);
  assert.equal(last.nextLlmEventIndex, null);
});

test('unsorted producer frames retain source array indices without mutation', () => {
  const events = [event(5, 10), event(1, 2, { type: 'LLMCallEvent' }), event(2, 2)];
  const original = events.slice();
  const index = createTimeSyncIndex(events);
  assert.deepEqual(index.entries.map(item => item.sourceIndex), [1, 2, 0]);
  assert.deepEqual(events, original);
  assert.deepEqual(getContextFromIndex(index, 2).frameClusterIndices, [1, 2]);
  assert.equal(getContextFromIndex(index, 2).nextEventIndex, 0);
});

test('nested legacy detection and projection merge by camera, with metres converted to mm', () => {
  const events = [event(0, 0, { type: 'StateEnterEvent', state_id: 'custom', snapshot: { active_camera: 'camera_b' } }),
    event(1, 2, { state_id: 'custom', call: { name: 'arbitrary_observer', arguments: { camera_id: 'camera_b', target_desc: 'box' } },
      result: { ok: true, data: { bbox: { u1: 10, v1: 20, u2: 30, v2: 40 } } } }),
    event(2, 3, { state_id: 'custom', call: { name: 'arbitrary_projector', arguments: { camera_id: 'camera_b', bbox: [10, 20, 30, 40] } },
      result: { ok: true, data: { pose_world: { xyz: [.2, .1, .3] }, size_xyz: [.04, .05, .06] } } })];
  const detection = getEventsAtOrBeforeFrame(events, 3).detections[0];
  assert.equal(detection.cameraId, 'camera_b');
  assert.deepEqual(detection.bbox, [10, 20, 30, 40]);
  assert.deepEqual(detection.worldXYZ, [.2, .1, .3]);
  assert.deepEqual(detection.sizeMm, [40, 50, 60]);
  assert.equal(detection.inWorkspace, null);
  assert.equal(getEventsAtOrBeforeFrame(events, 1).detections.length, 0);
});

test('fresh observations clear old 3D data; split tool records recover their call', () => {
  const events = [event(0, 0, { call: { name: 'anything', arguments: { camera_id: 'camera_a' } }, result: { ok: true, world_xyz: [1, 2, 3] } }),
    event(1, 1, { type: 'ToolCallEvent', call: { name: 'anything_else', arguments: { camera_id: 'camera_a' } } }),
    event(2, 1, { type: 'ToolResultEvent', result: { ok: true, data: { bbox_1000: [1, 2, 3, 4] } } })];
  const sync = getEventsAtOrBeforeFrame(events, 1);
  assert.equal(sync.detections[0].cameraId, 'camera_a');
  assert.equal(sync.detections[0].toolName, 'anything_else');
  assert.equal(sync.detections[0].worldXYZ, null);
  assert.equal(sync.detections[0].bboxSpace, 'normalized_1000');
  const index = createTimeSyncIndex(events);
  assert.deepEqual(getContextFromIndex(index, 0).detections[0].worldXYZ, [1, 2, 3]);
  assert.equal(getContextFromIndex(index, 1).detections[0].worldXYZ, null);
});

test('failed tool results never become successful spatial observations', () => {
  const events = [event(0, 2, { result: { ok: false, bbox_1000: [0, 0, 1000, 1000] } })];
  assert.deepEqual(getEventsAtOrBeforeFrame(events, 2).detections, []);
});

test('camera-relative normalized box maps to second viewport with header and display scale', () => {
  assert.deepEqual(mapDetectionToVideo(box, ['camera_a', 'camera_b'], 512, 512, 40, 1024, 552), [563.2, 142.4, 204.8, 307.20000000000005]);
  const actual = mapDetectionToVideo(box, ['camera_a', 'camera_b'], 512, 512, 40, 512, 276)!;
  const expected = [281.6, 71.2, 102.4, 153.6];
  actual.forEach((value, index) => assert.ok(Math.abs(value - expected[index]) < .00001));
});

test('unknown multi-camera output is never guessed into the first viewport', () => {
  assert.equal(mapDetectionToVideo({ ...box, cameraId: null }, ['camera_a', 'camera_b'], 512, 512, 0, 1024, 512), null);
  assert.equal(mapDetectionToVideo({ ...box, cameraId: 'other' }, ['camera_a', 'camera_b'], 512, 512, 0, 1024, 512), null);
  assert.ok(mapDetectionToVideo({ ...box, cameraId: null }, ['only_camera'], 512, 512, 0, 512, 512));
});

test('pixel boxes use declared source dimensions, clamp outliers and reject zero areas', () => {
  const pixels = { ...box, bbox: [-30, 20, 700, 60], bboxSpace: 'pixels' as const };
  assert.deepEqual(mapDetectionToVideo(pixels, ['camera_b'], 640, 480, 40, 640, 520,
    [{ camera_id: 'camera_b', label: '', width: 320, height: 240, has_depth: false }]), [0, 80, 640, 80]);
  assert.equal(mapDetectionToVideo({ ...box, bbox: [4, 4, 4, 4] }, ['camera_b'], 512, 512, 0, 512, 512), null);
  assert.equal(mapDetectionToVideo(box, [], 512, 512, 0, 512, 512), null);
  assert.equal(mapDetectionToVideo({ ...box, bbox: [NaN, 0, 1, 1] }, ['camera_b'], 512, 512, 0, 512, 512), null);
  assert.equal(mapDetectionToVideo(box, ['camera_b'], 512, 512, -1, 512, 512), null);
});
