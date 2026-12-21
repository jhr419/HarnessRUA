import { test } from 'node:test';
import assert from 'node:assert/strict';
import { dialogue, playbackSpeed, replayMarks } from '../src/utils/copilot.ts';
import { createTimeSyncIndex, getContextFromIndex } from '../src/utils/timeSync.ts';
import type { SyncedEventRecord as Event } from '../src/types/protocol.ts';
function row(type: string, frame: number, data: Record<string, unknown>): Event {
  return {
    type,
    video_frame_idx: frame,
    event_index: frame,
    sim_time_s: 0,
    wall_clock_s: frame / 20,
    pruned_from_llm_context: false,
    resolved_image_urls: [],
    ...data,
  };
}
const state = (i: number, state_id: string) => row('StateEnterEvent', i, { state_id });
const mark = (kind: string) => ({ kind, camera_id: 'eye', bbox_1000: [10, 10, 80, 90] });
test('grasp, candidate and destination locks survive motion and expire on transition', () => {
  const events = [
    state(0, 'FIND_OBJECT'),
    row('LLMCallEvent', 1, { visual_marks: [{ ...mark('candidate'), selected: true }] }),
    row('ToolEvent', 2, { result: { ok: true, data: { visual_marks: [mark('target_lock')] } } }),
    state(3, 'APPROACH'),
    state(4, 'GRASP_EXECUTE'),
    state(5, 'FIND_PLACE'),
    row('ToolEvent', 6, { result: { data: { visual_marks: [mark('dest_lock')] } } }),
    state(7, 'PLACE_EXECUTE'),
    state(8, 'VERIFY_DONE'),
  ];
  for (const i of [3, 4])
    assert.deepEqual(
      dialogue(events, i).marks.map((m) => m.kind),
      ['candidate', 'target_lock'],
    );
  assert.equal(dialogue(events, 5).marks.length, 0);
  assert.equal(dialogue(events, 7).marks[0].kind, 'dest_lock');
  assert.equal(dialogue(events, 8).marks.length, 0);
});
test('speed is restored at first motion frame and missing phase is compatible', () => {
  assert.deepEqual(
    ['thinking', 'motion', undefined].map((x) => playbackSpeed(0.5, true, x)),
    [4, 0.5, 0.5],
  );
  assert.equal(playbackSpeed(1, false, 'thinking'), 1);
});
test('dialogue never shows a future decision and keeps model input during action', () => {
  const events = ['request_started', 'reasoning_delta', 'decision_summary'].map((stage, i) =>
    row('LLMThinkingEvent', i * 10, {
      stage,
      purpose: 'init_plan',
      text: ['', 'checking', 'place'][i],
      call_seq: 1,
    }),
  );
  events.push(
    row('LLMCallEvent', 21, { call_seq: 1, resolved_image_urls: ['input.png'] }),
    state(22, 'GRASP_EXECUTE'),
  );
  const index = createTimeSyncIndex(events);
  const at = (frame: number) => dialogue(events, getContextFromIndex(index, frame).latestEventIndex ?? -1);
  assert(at(1).pending);
  assert.equal(at(15).thought, 'checking');
  assert.equal(at(22).thought, 'place');
  assert.deepEqual(at(22).images, ['input.png']);
});
test('legacy response and camera detection restore focus and projection', () => {
  const events = [
    row('LLMCallEvent', 0, {
      raw_response: { parsed: { assessment: { choice: 'rim' }, bbox_1000: [20, 25, 45, 90] } },
    }),
  ];
  const inf = dialogue(events, 0, 'eye');
  assert.match(inf.thought, /rim/);
  assert.equal(inf.marks[0].kind, 'vlm_focus');
  const marks = replayMarks(
    [],
    null,
    [
      {
        bbox: [10, 20, 30, 50],
        bboxSpace: 'pixels',
        cameraId: 'eye',
        sizeMm: null,
        worldXYZ: null,
        inWorkspace: null,
        label: 'bowl',
        stateId: 'FIND_OBJECT',
        eventIndex: 0,
        toolName: 'project',
      },
    ],
    'GRASP_EXECUTE',
    { camera_ids: ['eye'], camera_width: 100, camera_height: 100, header_height: 10 },
  );
  assert.deepEqual(marks[0].bbox_1000, [100, 200, 300, 500]);
});
test('retreat cannot restore a destination after release', () => {
  const events = [
    state(0, 'PLACE_EXECUTE'),
    row('ToolEvent', 1, {
      call: { name: 'exec_gripper', arguments: { action: 'open' } },
      result: { ok: true },
    }),
    row('ToolEvent', 2, { result: { data: { visual_marks: [mark('dest_lock')] } } }),
  ];
  assert.equal(dialogue(events).marks.length, 0);
  assert.equal(dialogue([...events, state(3, 'FIND_OBJECT')]).released, false);
});
