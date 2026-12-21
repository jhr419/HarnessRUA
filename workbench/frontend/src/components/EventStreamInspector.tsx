import { useEffect, useMemo, useRef, useState } from 'react';
import type { SyncedEventRecord, WorkbenchManifest } from '../types/protocol';
import { eventKind, eventTitle } from '../utils/presentation';
import { sortedEvents, toolFailure } from '../utils/inspector';
import { record, text } from '../utils/records';
import JsonBlock from './JsonBlock';
interface Props { events: SyncedEventRecord[]; manifest: WorkbenchManifest; frame: number; active: number | null; onSelect: (index: number) => void; visible?: boolean }
export default function EventStreamInspector({ events, manifest, frame, active, onSelect, visible = true }: Props) {
  const [follow, setFollow] = useState(true);
  const list = useRef<HTMLDivElement | null>(null);
  const selected = useRef<HTMLButtonElement | null>(null);
  const rows = useMemo(() => {
    const sorted = sortedEvents(events), groups = new Map<string, number[]>();
    for (const { event, index } of sorted) if (event.pruned_from_llm_context) {
      const key = text(event.retry_group, String(index)); groups.set(key, [...(groups.get(key) || []), index]);
    }
    const seen = new Set<string>();
    return sorted.flatMap(({ event, index }) => {
      const key = text(event.retry_group, String(index));
      if (!event.pruned_from_llm_context) return [{ indices: [index], pruned: false }];
      if (seen.has(key)) return [];
      seen.add(key); return [{ indices: groups.get(key) || [index], pruned: true }];
    });
  }, [events]);
  useEffect(() => {
    if (visible && follow && list.current && selected.current) list.current.scrollTo({ top: Math.max(0, selected.current.offsetTop - list.current.clientHeight / 2), behavior: 'instant' });
  }, [active, follow, visible]);
  const event = active === null ? null : events[active];
  const failure = event ? toolFailure(event) : null;
  function row(index: number) {
    const item = events[index], error = toolFailure(item);
    return <button key={index} ref={index === active ? selected : undefined} className={`event-row ${item.video_frame_idx === frame ? 'in-cluster' : ''} ${active === index ? 'selected' : ''} ${error ? 'failed-row' : ''}`} aria-pressed={active === index} onClick={() => onSelect(index)}>
      <span className={`event-mark ${eventKind(item)}`} /><div><strong>{eventTitle(item, manifest)}</strong><small>#{item.event_index} · Frame {item.video_frame_idx}{error ? ` · ${error.code}` : ''}</small></div><code>{item.wall_clock_s.toFixed(1)}s</code></button>;
  }
  return <div className="event-inspector"><label className="follow-toggle"><input type="checkbox" checked={follow} onChange={event => setFollow(event.currentTarget.checked)} />跟随播放自动滚动</label>
    <div ref={list} className="event-list" role="list" aria-label="完整事件流">{rows.map(({ indices, pruned }) => pruned ? <details key={indices[0]} className={`pruned-group ${indices.some(index => events[index].video_frame_idx === frame) ? 'in-cluster' : ''}`} open={active !== null && indices.includes(active) ? true : undefined}>
      <summary>L1 已剪枝重试 · {indices.length} 条</summary>{indices.map(row)}</details> : row(indices[0]))}</div>
    <div className="event-detail"><h3>{event ? eventTitle(event, manifest) : '选择事件检查 I/O'}</h3>
      {failure && <div className="failure-message" role="status"><b>{failure.code}</b><p>{failure.message || '工具返回失败结果'}</p></div>}
      {event && <><details open><summary>工具入参 / Call</summary><JsonBlock value={event.call ?? null} /></details><details open><summary>结果 / Result</summary><JsonBlock value={event.result ?? null} /></details><details><summary>完整事件 #{event.event_index}</summary><JsonBlock value={event} /></details></>}
      {!events.length && <p className="inspector-empty">尚无事件</p>}
      {event && Object.keys(record(event.result)).length === 0 && <small className="muted">该记录不是工具结果，完整内容见上方事件。</small>}
    </div></div>;
}
