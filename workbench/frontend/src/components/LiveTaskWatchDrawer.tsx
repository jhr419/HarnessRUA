import { useEffect, useRef, useState } from 'react';
import { Maximize2, X, Film } from 'lucide-react';
import { api } from '../utils/api';
import type { SyncedEventRecord } from '../types/protocol';
import { dialogue, marksOf, type Layout } from '../utils/copilot';
import VisualMarksCanvas, { MarkFilters } from './VisualMarksCanvas';
import CoPilotDialogueBar from './CoPilotDialogueBar';
import ExportPack from './ExportPack';
import type { Job } from './BatchRunMonitor';

type State = Layout & {
  state_id: string;
  active_tool: string;
  active_visual_marks: unknown;
  wall_clock_s: number;
  sim_time_s: number;
  instruction: string;
};
type Packet = {
  events: SyncedEventRecord[];
  status: string;
  live_state?: State;
  preview_url?: string;
  episode_uid?: string;
};
type Props = {
  rid: string;
  job: Job;
  jobs: Job[];
  close: () => void;
  replay: (uid: string) => void;
};

export default function LiveTaskWatchDrawer({ rid, job, jobs, close, replay }: Props) {
  const ref = useRef<HTMLDialogElement | null>(null);
  const [ids, setIds] = useState([job.job_id]);
  const [focus, zoom] = useState('');
  const watching = jobs.filter((j) => ids.includes(j.job_id));
  const more = jobs.filter((j) => j.status === 'running' && !ids.includes(j.job_id));
  useEffect(() => {
    const dialog = ref.current!;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  function remove(id: string) {
    if (watching.length === 1) return close();
    setIds((prev) => prev.filter((x) => x !== id));
    zoom('');
  }
  return (
    <dialog
      className={'peek wall' + (watching.length > 1 && !focus ? ' multi' : '')}
      ref={ref}
      onClose={close}
    >
      <div className="row peek-head">
        <b>实时观察 · {watching.length}</b>
        <select
          aria-label="添加观察任务"
          disabled={!more.length}
          value=""
          onChange={(e) => {
            setIds([...ids, e.target.value]);
            zoom('');
          }}
        >
          <option value="" disabled>
            {more.length ? '＋ 同屏盯盘' : '已选全部活跃任务'}
          </option>
          {more.map((j) => (
            <option key={j.job_id} value={j.job_id}>
              W{j.worker_rank + 1} · {j.job_id}
            </option>
          ))}
        </select>
        <button
          disabled={!more.length}
          onClick={() => {
            setIds([...ids, ...more.map((j) => j.job_id)]);
            zoom('');
          }}
        >
          同屏看全部活跃 Worker
        </button>
        <button aria-label="关闭观察窗" onClick={close}>
          <X size={18} />
        </button>
      </div>
      <div className="watch-grid" data-count={watching.length}>
        {watching.map((j) => (
          <article key={j.job_id} hidden={!!focus && focus !== j.job_id}>
            <div className="tile-title">
              <strong>
                {j.worker_rank == null ? '排队' : 'W' + (j.worker_rank + 1)} · {j.benchmark} #{j.task_id} · EP
                {j.episode_idx}
              </strong>
              {watching.length > 1 && (
                <button onClick={() => zoom(focus ? '' : j.job_id)}>
                  <Maximize2 size={12} /> {focus ? '返回宫格' : '放大聚焦'}
                </button>
              )}
              <button onClick={() => remove(j.job_id)}>取消观察</button>
            </div>
            <TaskFeed rid={rid} job={j} close={close} replay={replay} />
          </article>
        ))}
      </div>
    </dialog>
  );
}

function TaskFeed({ rid, job, close, replay }: Omit<Props, 'jobs'>) {
  const [packet, set] = useState<Packet>({ events: [], status: job.status }),
    [mask, filter] = useState(7),
    [error, fail] = useState('');
  const base =
    '/api/v2/runs/' + encodeURIComponent(rid) + '/jobs/' + encodeURIComponent(job.job_id) + '/peek';
  useEffect(() => {
    const lease = base + '?viewer=' + crypto.getRandomValues(new Uint32Array(4)).join('-');
    const controller = new AbortController();
    let stopped = false,
      after = -1,
      timer = 0;
    const release = () => {
      void fetch(lease, { method: 'DELETE', keepalive: true }).catch(() => {});
    };
    async function poll() {
      try {
        const data = await api<Packet>(lease + '&after_event_idx=' + after, {
          method: 'POST',
          signal: controller.signal,
        });
        if (stopped) return;
        fail('');
        after = data.events.at(-1)?.event_index ?? after;
        set((prev) => ({ ...data, events: prev.events.concat(data.events) }));
        if (!['running', 'queued'].includes(data.status)) {
          release();
          return;
        }
      } catch {
        if (!stopped) fail('观察连接中断，正在重连…');
      }
      if (!stopped) timer = window.setTimeout(poll, 260);
    }
    if (['running', 'queued'].includes(job.status)) void poll();
    window.addEventListener('pagehide', release);
    return () => {
      stopped = true;
      controller.abort();
      clearTimeout(timer);
      release();
      window.removeEventListener('pagehide', release);
    };
  }, [base]);
  const s = packet.live_state,
    info = dialogue(packet.events),
    marks = marksOf(s?.active_visual_marks).filter(
      (m) => !info.released || (m.kind !== 'dest_lock' && m.lifecycle !== 'until_place_done'),
    );
  const finished =
    !['running', 'queued'].includes(packet.status) || !['running', 'queued'].includes(job.status);
  const uid = job.episode_uid || packet.episode_uid;
  return (
    <>
      {finished && <div className="muted">任务已结束</div>}
      <div className="row peek-tools">
        <span>{s?.instruction || job.job_id}</span>
        <MarkFilters mask={mask} set={filter} />
      </div>
      <div className="video-viewport">
        {packet.preview_url ? (
          <>
            <img src={packet.preview_url} alt="实时双摄预览" />
            {s && <VisualMarksCanvas layout={s} marks={marks} mask={mask} />}
          </>
        ) : (
          <div className="empty">
            {finished ? '未记录实时画面' : packet.status === 'queued' ? '正在排队…' : '等待仿真重置和首帧…'}
          </div>
        )}
      </div>
      <CoPilotDialogueBar
        info={info}
        state={s?.state_id || job.state_id}
        tool={s?.active_tool}
        marks={marks}
      />
      {error && <p className="bad">{error}</p>}
      {finished && uid && (
        <div className="row peek-end">
          <button
            className="primary-button"
            onClick={() => {
              close();
              replay(uid);
            }}
          >
            <Film size={14} />
            转入完整录像回放
          </button>
          <ExportPack ids={[uid]} />
        </div>
      )}
    </>
  );
}
