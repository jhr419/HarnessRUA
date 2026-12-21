import type { SyncedEventRecord as Event } from '../types/protocol.ts';
import { record, numbers, text } from './records.ts';
import type { DetectionResult } from './timeSync.ts';

export type Mark = {
  kind: string;
  camera_id: string;
  mark_id?: string;
  label?: string;
  selected?: boolean | null;
  lifecycle?: string;
  bbox_1000?: number[] | null;
  point_1000?: number[] | null;
  polyline_1000?: number[][] | null;
  world_xyz?: number[];
  size_mm?: number[];
  in_workspace?: boolean | null;
};
export type Layout = {
  camera_ids: string[];
  camera_width: number;
  camera_height: number;
  header_height: number;
};
export const playbackSpeed = (base: number, fast: boolean, phase?: string) =>
  fast && phase === 'thinking' ? 4 : base;

function response(e: Event) {
  const raw = record(e.raw_response);
  let parsed = record(raw.parsed || raw);
  if (Array.isArray(raw.choices)) {
    try {
      parsed = record(JSON.parse(text(record(record(raw.choices[0]).message).content)));
    } catch {
      /* historical API responses can be incomplete */
    }
  }
  return { raw, parsed };
}
const readable = (v: unknown): string =>
  Array.isArray(v) ? v.map(readable).join(' · ') : typeof v === 'object' && v ? JSON.stringify(v) : text(v);
function summarize(e: Event) {
  const { raw, parsed: p } = response(e);
  const a = record(p.assessment);
  const steps = Array.isArray(p.task_plan)
    ? p.task_plan.map((step) => {
        const s = record(step);
        return [s.target_name, s.dest_name || s.direction].filter(Boolean).join(' → ');
      })
    : [];
  return (
    [
      a.choice,
      a.reason,
      a.risks,
      p.diagnosis,
      p.reason,
      p.transition,
      raw.reasoning_summary,
      steps,
      p.entity_id,
      p.label_check,
      p.note,
      p.bbox_1000 && JSON.stringify(p.bbox_1000),
      p.message,
    ]
      .map(readable)
      .filter(Boolean)
      .join(' · ') || readable(p.assessment)
  );
}
export function marksOf(v: unknown): Mark[] {
  return Array.isArray(v)
    ? v.filter((m) => typeof m?.camera_id === 'string' && typeof m?.kind === 'string')
    : [];
}
export function dialogue(events: Event[], until = events.length - 1, firstCamera = '') {
  let purpose = '',
    thought = '',
    pending = false,
    released = false,
    images: string[] = [],
    action = '',
    state = '',
    skill = '',
    error = '',
    duration = '',
    camera = firstCamera;
  let marks: Mark[] = [];
  const expire = (life: string) => {
    marks = marks.filter((m) => m.lifecycle !== life);
  };
  for (let i = 0; i <= until && i < events.length; i++) {
    const e = events[i],
      call = record(e.call),
      tool = text(call.name),
      result = record(e.result),
      data = record(result.data);
    if (e.type === 'StateEnterEvent') {
      state = text(e.state_id);
      if (state === 'FIND_OBJECT' || state === 'FIND_PLACE') released = false;
      action = '';
      error = '';
      duration = '';
      camera = text(record(e.snapshot).active_camera, camera);
      if (
        [
          'FIND_PLACE',
          'FIND_OBJECT',
          'LLM_RECOVERY',
          'SAFE_STOP',
          'VERIFY_DONE',
          'DONE',
          'VERIFY_GRASP',
        ].includes(state)
      ) {
        marks = [];
        skill = '';
      }
    }
    if (e.type === 'LLMThinkingEvent') {
      purpose = text(e.purpose);
      pending = e.stage === 'request_started' || e.stage === 'reasoning_delta';
      if (e.stage === 'request_started') {
        images = [];
        thought = '';
      } else if (e.stage === 'reasoning_delta') thought += text(e.text);
      else thought = text(e.text);
    }
    if (e.type === 'LLMCallEvent') {
      if (e.call_seq == null || e.call_seq !== events[i - 1]?.call_seq || pending) thought = summarize(e);
      pending = false;
      purpose = text(e.purpose);
      images = e.resolved_image_urls || [];
      const box = numbers(response(e).parsed.bbox_1000, 4);
      if (box && purpose !== 'detect_target_zoom' && camera)
        marks = [
          ...marks.filter((m) => m.kind !== 'vlm_focus'),
          { kind: 'vlm_focus', camera_id: camera, bbox_1000: box, label: purpose, lifecycle: 'transient' },
        ];
    }
    if (e.type === 'ExceptionEscalationEvent') {
      marks = [];
      error = text(e.reason);
    }
    if (tool) {
      camera = text(record(call.arguments).camera_id, camera);
      action = tool;
      if (e.type === 'ToolCallEvent') {
        error = '';
        duration = '';
      }
      if (e.type === 'ToolEvent') {
        if (tool === 'exec_motion') expire('until_motion_done');
        if (tool.startsWith('recov_reset')) marks = [];
        if (result.ok === false) error = [result.error, result.message].filter(Boolean).join(' · ');
        skill = text(data.skill_id, skill);
        const dt = data.elapsed_s ?? record(data.execution).elapsed_s ?? record(result.execution).elapsed_s;
        if (typeof dt === 'number') duration = dt.toFixed(2) + ' s';
      }
    }
    const incoming = marksOf(data.visual_marks ?? e.visual_marks);
    if (incoming.length) {
      const kinds = new Set(incoming.map((m) => m.kind));
      marks = marks.filter(
        (m) =>
          !kinds.has(m.kind) &&
          !(m.kind === 'vlm_focus' && (kinds.has('target_lock') || kinds.has('dest_lock'))),
      );
      marks.push(...incoming);
    }
    if (
      tool === 'exec_gripper' &&
      record(call.arguments).action === 'open' &&
      e.type === 'ToolEvent' &&
      result.ok &&
      state === 'PLACE_EXECUTE'
    )
      released = true;
  }
  if (released) marks = marks.filter((m) => m.kind !== 'dest_lock' && m.lifecycle !== 'until_place_done');
  return { released, purpose, thought, pending, images, action, state, skill, error, duration, marks };
}
export function replayMarks(
  current: Mark[],
  projected: unknown,
  detections: DetectionResult[],
  state: string,
  layout: Layout,
  released = false,
) {
  if (['DONE', 'SUCCESS', 'FAILED', 'SAFE_STOP', 'FINAL_HOLD'].includes(state)) return [];
  const live = marksOf(projected).filter(
    (m) =>
      !(m.kind === 'dest_lock' && state === 'PLACE_EXECUTE' && !current.some((x) => x.kind === 'dest_lock')),
  );
  const out = [...current.filter((m) => !live.some((p) => p.kind === m.kind)), ...live];
  if (
    !released &&
    !Array.isArray(projected) &&
    !out.some((m) => m.kind.endsWith('_lock')) &&
    !['VERIFY_DONE', 'DONE', 'SUCCESS', 'FAILED', 'LLM_RECOVERY', 'SAFE_STOP', 'VERIFY_GRASP'].includes(state)
  ) {
    for (const d of detections) {
      if (!d.bbox || !d.cameraId) continue;
      const dest = /PLACE/.test(d.stateId);
      if (
        (!dest && /PLACE/.test(state)) ||
        (dest && /GRASP|OBJECT/.test(state)) ||
        (d.stateId !== state && /FIND_/.test(state))
      )
        continue;
      out.push({
        kind: dest ? 'dest_lock' : 'target_lock',
        camera_id: d.cameraId,
        label: d.label,
        bbox_1000:
          d.bboxSpace === 'pixels'
            ? d.bbox.map((x, i) => (x * 1000) / (i % 2 ? layout.camera_height : layout.camera_width))
            : d.bbox,
        world_xyz: d.worldXYZ || undefined,
        size_mm: d.sizeMm || undefined,
        in_workspace: d.inWorkspace,
      });
    }
  }
  return out;
}
