import type { EpisodeBundleDetail } from '../types/protocol';
import { record, text } from '../utils/records';

function steps(value: unknown, title: string) {
  if (!Array.isArray(value)) return null;
  return (
    <section>
      <b>{title}</b>
      {value.map((x, i) => (
        <p key={i}>
          <code>
            {x.step_id} · {x.action_desc}
          </code>
          {x.persistence === 'temporary' && <em>临时暂存</em>} {x.target_name} →{' '}
          {x.dest_name || x.direction}
        </p>
      ))}
    </section>
  );
}
export default function DecisionAuditPanel({
  episode: d,
  onSelect,
  onSeek,
}: {
  episode: EpisodeBundleDetail;
  onSelect: (i: number) => void;
  onSeek: (f: number) => void;
}) {
  const n = d.summary.lift_contact_steps;
  return (
    <div className="audit pad">
      <div className="row">
        <b>重编排 {d.summary.replans} 次</b>
        <span className={n === null ? 'muted' : n ? 'bad' : 'good'}>
          {n === null ? '无提升接触数据' : `提升新增接触 · ${n} 步`}
        </span>
      </div>
      {d.lift_contacts.map((x, i) => (
        <button key={i} className="bad" onClick={() => onSeek(Number(x.video_frame_idx))}>
          ▶ 帧 {String(x.video_frame_idx)} · {text(x.entity)} / {text(x.contact)}
        </button>
      ))}
      {d.decision_events.map((e) => {
        const v = record(e.details),
          a = record(v.assessment || record(v.response).assessment);
        return (
          <article key={e.event_index}>
            <button onClick={() => onSelect(d.events.findIndex((j) => j.event_index === e.event_index))}>
              ▶ {text(e.purpose)} · {text(e.action)} · 帧 {e.video_frame_idx}
            </button>
            {Object.entries(a).map(([k, val]) => (
              <p key={k}>
                <b className={k === 'risks' ? 'bad' : ''}>{k}</b>{' '}
                {Array.isArray(val)
                  ? val.map((s, i) => (
                      <span className="evidence" key={i}>
                        {typeof s === 'string' ? s : JSON.stringify(s)}
                      </span>
                    ))
                  : typeof val === 'string'
                    ? val
                    : JSON.stringify(val)}
              </p>
            ))}
            {steps(v.steps, '执行序列')}
            {steps(v.previous, '调整前')}
            {steps(v.accepted, '调整后')}
            {v.next_step != null && <p>继续步骤 {String(v.next_step)}</p>}
          </article>
        );
      })}
      {!d.decision_events.length && <p>此记录未包含结构化决策事件。</p>}
      {d.decisions_md && (
        <details>
          <summary>查看原始 decisions.md</summary>
          <pre>{d.decisions_md}</pre>
        </details>
      )}
    </div>
  );
}
