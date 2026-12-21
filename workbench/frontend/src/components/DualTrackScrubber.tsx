import { useMemo } from 'react';
import type { EpisodeBundleDetail, StateSegment } from '../types/protocol';
import { eventKind, eventTitle, stateColor } from '../utils/presentation';
import { createTimeSyncIndex } from '../utils/timeSync';

interface Props {
  episode: EpisodeBundleDetail;
  frame: number;
  totalFrames: number;
  selectedEventIndex: number | null;
  onSeek: (frame: number) => void;
  onSelectEvent: (index: number) => void;
}
export default function DualTrackScrubber({
  episode,
  frame,
  totalFrames,
  selectedEventIndex,
  onSeek,
  onSelectEvent,
}: Props) {
  const groups = useMemo(() => {
    const result = new Map<number, number[]>();
    for (const { event, sourceIndex } of createTimeSyncIndex(episode.events).entries) {
      if (!['llm', 'tool', 'exception'].includes(eventKind(event))) continue;
      const indices = result.get(event.video_frame_idx) || [];
      indices.push(sourceIndex);
      result.set(event.video_frame_idx, indices);
    }
    return [...result.entries()];
  }, [episode]);
  const instantGroups = useMemo(() => {
    const result = new Map<number, StateSegment[]>();
    for (const segment of episode.state_segments) {
      if (segment.start_frame !== segment.end_frame) continue;
      result.set(segment.start_frame, [...(result.get(segment.start_frame) || []), segment]);
    }
    return [...result.entries()];
  }, [episode]);
  function selectState(segment: StateSegment) {
    const index = episode.events.findIndex((event) => event.event_index === segment.start_event_idx);
    if (index >= 0) onSelectEvent(index);
    else onSeek(segment.start_frame);
  }
  const phases = useMemo(() => {
    const groups: { start: number; end: number; phase: string }[] = [];
    for (const f of episode.frames) {
      const last = groups.at(-1);
      if (last && last.phase === f.phase) last.end = f.frame_index;
      else groups.push({ start: f.frame_index, end: f.frame_index, phase: f.phase });
    }
    return groups;
  }, [episode]);
  const span = Math.max(1, totalFrames);
  const percent = (index: number) => Math.min(100, Math.max(0, (index / Math.max(1, totalFrames - 1)) * 100));
  return (
    <section className="timeline panel" aria-label="双轨时间轴">
      <div className="section-heading">
        <div>
          <span className="eyebrow">SYNCHRONIZED TIMELINE</span>
          <h3>全链路时间轴</h3>
        </div>
        <span className="timeline-legend">
          <i className="dot llm" />
          LLM <i className="dot tool" />
          工具 <i className="dot exception" />
          异常
        </span>
      </div>
      {!!phases.length && (
        <div className="track-layout">
          <span className="track-label">阶段</span>
          <div className="phase-track">
            {phases.map((x) => (
              <button
                key={x.start}
                className={x.phase === 'thinking' ? 'think' : ''}
                style={{
                  left: (x.start / span) * 100 + '%',
                  width: ((x.end - x.start + 1) / span) * 100 + '%',
                }}
                onClick={() => onSeek(x.start)}
                title={x.phase + ' · ' + x.start + '–' + x.end}
              >
                {x.phase === 'thinking' ? '思考' : '运动'}
              </button>
            ))}
            <span className="track-cursor" style={{ left: percent(frame) + '%' }} />
          </div>
        </div>
      )}
      <div className="track-layout">
        <span className="track-label">STATE</span>
        <div className="state-track">
          {episode.state_segments
            .filter((segment) => segment.start_frame !== segment.end_frame)
            .map((segment, index) => {
              const spec = episode.manifest.states.find((state) => state.state_id === segment.state_id);
              const color = stateColor(segment.state_id, episode.manifest, episode.summary.objective_success);
              const isInstant = segment.start_frame === segment.end_frame;
              return (
                <button
                  key={`${segment.state_id}-${index}`}
                  className={`state-segment ${isInstant ? 'instant' : ''}`}
                  style={{
                    left: `${Math.min(99.8, Math.max(0, (segment.start_frame / span) * 100))}%`,
                    width: `${Math.min(100 - (segment.start_frame / span) * 100, Math.max(0.3, ((segment.end_frame - segment.start_frame + 1) / span) * 100))}%`,
                    background: color,
                    zIndex: isInstant ? 2 + (index % 4) : 1,
                  }}
                  title={`${spec?.label || segment.state_id} · Frame ${segment.start_frame}–${segment.end_frame}`}
                  aria-label={`跳转状态 ${spec?.label || segment.state_id}，帧 ${segment.start_frame}`}
                  onClick={() => selectState(segment)}
                >
                  {!isInstant && <span>{spec?.label || segment.state_id}</span>}
                </button>
              );
            })}
          {instantGroups.map(([instantFrame, segments]) => {
            const currentEvent =
              selectedEventIndex === null ? null : episode.events[selectedEventIndex]?.event_index;
            const position = segments.findIndex((segment) => segment.start_event_idx === currentEvent);
            const next = segments[(position + 1) % segments.length];
            const names = segments.map(
              (segment) =>
                episode.manifest.states.find((state) => state.state_id === segment.state_id)?.label ||
                segment.state_id,
            );
            const colors = segments.map(
              (segment, index) =>
                `${stateColor(segment.state_id, episode.manifest, episode.summary.objective_success)} ${(index / segments.length) * 100}% ${((index + 1) / segments.length) * 100}%`,
            );
            return (
              <button
                key={`instant-${instantFrame}`}
                className="instant-states"
                style={{
                  left: `${percent(instantFrame)}%`,
                  background:
                    segments.length === 1
                      ? stateColor(segments[0].state_id, episode.manifest, episode.summary.objective_success)
                      : `linear-gradient(to bottom, ${colors.join(', ')})`,
                }}
                title={`Frame ${instantFrame} · 同帧状态：${names.join(' → ')}。点击逐条查看。`}
                aria-label={`帧 ${instantFrame}，${segments.length} 个瞬时状态，点击逐条查看`}
                onClick={() => selectState(next)}
              >
                <span>{segments.length > 1 ? segments.length : ''}</span>
              </button>
            );
          })}
          <span className="track-cursor" style={{ left: `${percent(frame)}%` }} />
        </div>
      </div>
      <div className="track-layout">
        <span className="track-label">EVENT</span>
        <div className="event-track">
          {groups.map(([eventFrame, indices]) => {
            const kind = indices.some((index) => eventKind(episode.events[index]) === 'exception')
              ? 'exception'
              : indices.some((index) => eventKind(episode.events[index]) === 'llm')
                ? 'llm'
                : 'tool';
            const position = selectedEventIndex === null ? -1 : indices.indexOf(selectedEventIndex);
            const target = indices[(position + 1) % indices.length];
            return (
              <button
                key={eventFrame}
                className={`event-pin ${kind} ${eventFrame === frame ? 'current' : ''}`}
                style={{ left: `${percent(eventFrame)}%` }}
                title={`Frame ${eventFrame} · ${indices.length} 条事件\n${indices.map((index) => eventTitle(episode.events[index], episode.manifest)).join('\n')}`}
                aria-label={`帧 ${eventFrame}，${indices.length} 条事件，点击逐条查看`}
                onClick={() => onSelectEvent(target)}
              >
                <span className="pin-shape" />
                {indices.length > 1 && <b>{indices.length}</b>}
              </button>
            );
          })}
          <span className="track-cursor" style={{ left: `${percent(frame)}%` }} />
        </div>
      </div>
      <div className="scrub-row">
        <span>0</span>
        <input
          aria-label="视频帧游标"
          type="range"
          min={0}
          max={Math.max(0, totalFrames - 1)}
          step={1}
          value={frame}
          disabled={!totalFrames}
          onChange={(event) => onSeek(Number(event.currentTarget.value))}
        />
        <span>{Math.max(0, totalFrames - 1)}</span>
      </div>
      <div className="timeline-note">
        <span>点击状态或事件锚点，画面与日志同步定位</span>
        <span>
          {episode.events.length} events · {episode.state_segments.length} segments
        </span>
      </div>
    </section>
  );
}
