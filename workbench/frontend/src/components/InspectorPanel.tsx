import { useState } from 'react';
import DecisionAuditPanel from './DecisionAuditPanel';
import type { EpisodeBundleDetail, SyncedEventRecord, WorkbenchManifest } from '../types/protocol';
import EventStreamInspector from './EventStreamInspector';
import LlmCallXRayPanel from './LlmCallXRayPanel';
import WorldSnapshotPanel from './WorldSnapshotPanel';
interface Props {
  episode?: EpisodeBundleDetail;
  onSeek?: (i: number) => void;
  manifest: WorkbenchManifest;
  events: SyncedEventRecord[];
  frame: number;
  active: number | null;
  stateId: string;
  snapshot: unknown;
  onSelect: (index: number) => void;
  live?: boolean;
}
export default function InspectorPanel({
  episode,
  onSeek,
  manifest,
  events,
  frame,
  active,
  stateId,
  snapshot,
  onSelect,
  live = false,
}: Props) {
  const [tab, setTab] = useState('events');
  return (
    <aside className="inspector deep-inspector panel" aria-label="深度透视检查器">
      <div className="section-heading">
        <div>
          <span className="eyebrow">SYNCHRONIZED X-RAY</span>
          <h3>全链路检查器</h3>
        </div>
        <span className="count">{events.length}</span>
      </div>
      <nav className="inspector-tabs" aria-label="检查器标签">
        {[
          ['events', '事件 I/O'],
          ['llm', 'LLM X-Ray'],
          ['world', '世界快照'],
          ...(episode ? [['audit', '前瞻与决策审计']] : []),
        ].map(([id, label]) => (
          <button
            key={id}
            className={tab === id ? 'active' : ''}
            aria-pressed={tab === id}
            onClick={() => setTab(id)}
          >
            {label}
          </button>
        ))}
      </nav>
      <div hidden={tab !== 'events'}>
        <EventStreamInspector
          visible={tab === 'events'}
          events={events}
          manifest={manifest}
          frame={frame}
          active={active}
          onSelect={onSelect}
        />
      </div>
      <div hidden={tab !== 'llm'}>
        <LlmCallXRayPanel live={live} events={events} frame={frame} active={active} onSelect={onSelect} />
      </div>
      <div hidden={tab !== 'world'}>
        <WorldSnapshotPanel
          manifest={manifest}
          stateId={stateId}
          snapshot={snapshot}
          onState={(id) => {
            const matches = events
              .map((event, index) => ({ event, index }))
              .filter((item) => item.event.type === 'StateEnterEvent' && item.event.state_id === id);
            const target =
              [...matches].reverse().find((item) => item.event.video_frame_idx <= frame) || matches[0];
            if (target) onSelect(target.index);
          }}
        />
      </div>
      {tab === 'audit' && episode && onSeek && (
        <DecisionAuditPanel episode={episode} onSeek={onSeek} onSelect={onSelect} />
      )}
    </aside>
  );
}
