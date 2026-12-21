import { useState, useEffect, useRef } from 'react';
import { Activity, Square, Film, Eye } from 'lucide-react';
import { send, message } from '../system';
import { duration } from '../utils/presentation';
import type { EpisodeListItem } from '../types/protocol';
import ExportPack from './ExportPack';
import LiveTaskWatchDrawer from './LiveTaskWatchDrawer';
export type Job = {
  job_id: string;
  episode_uid: string;
  benchmark: string;
  episode_idx: number;
  task_id: number;
  status: string;
  worker_rank: number;
  state_id: string;
  llm_calls: number;
  sim_time_s: number;
  wall_clock_s: number;
  timestamp: number;
  recovery_triggers: number;
  metrics?: {
    lift_contact_steps?: number;
    harness_done: boolean;
    false_positive: boolean;
    infra_crash: boolean;
    objective_success: boolean;
    reason: string;
  };
};
type Run = {
  run_id: string;
  run_name: string;
  status: string;
  jobs: Job[];
  num_workers: number;
  workers: Record<string, string>;
  stderr_tail: string[];
};
interface Props {
  visible: boolean;
  current: string;
  replay: (id: string) => void;
  onFinish: () => void;
  recent: EpisodeListItem[];
}
const labels: Record<string, string> = {
  running: '运行中',
  queued: '排队',
  failed: '异常',
  cancelled: '已终止',
  finished: '完成',
  cancelling: '停止中',
  interrupted: '已中断',
};
export default function BatchRunMonitor({ visible, current, replay, onFinish, recent }: Props) {
  const [peek, watch] = useState('');
  const [runs, setRuns] = useState<Run[]>([]),
    [rid, select] = useState(''),
    [error, fail] = useState(''),
    [connected, status] = useState(false);
  const [, tick] = useState(0),
    seen = useRef(new Set<string>());
  useEffect(() => select(current), [current]);
  useEffect(() => {
    let closed = false,
      ws: WebSocket,
      timer = 0,
      refresh = 0;
    function connect() {
      const url = new URL('/ws/v2/runs', location.href);
      url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
      ws = new WebSocket(url);
      ws.onopen = () => status(true);
      ws.onmessage = (e) => {
        const packet = JSON.parse(e.data) as { runs?: Run[]; run: Run };
        if (packet.runs) {
          setRuns(packet.runs);
          return;
        }
        const r = packet.run;
        setRuns((prev) =>
          prev.some((v) => v.run_id === r.run_id)
            ? prev.map((v) => (v.run_id === r.run_id ? r : v))
            : [r, ...prev],
        );
        if (
          r.jobs.filter((j) => {
            if (!j.episode_uid || !j.metrics || seen.current.has(j.episode_uid)) return false;
            seen.current.add(j.episode_uid);
            return true;
          }).length
        ) {
          clearTimeout(refresh);
          refresh = window.setTimeout(onFinish, 700);
        }
      };
      ws.onclose = () => {
        if (!closed) {
          status(false);
          timer = window.setTimeout(connect, 1500);
        }
      };
    }
    connect();
    return () => {
      closed = true;
      clearTimeout(timer);
      clearTimeout(refresh);
      ws.close();
    };
  }, []);
  const run = runs.find((r) => r.run_id === rid) || runs[0],
    running = run?.status === 'running';
  useEffect(() => {
    if (visible && running) {
      const id = setInterval(() => tick((n) => n + 1), 1000);
      return () => clearInterval(id);
    }
  }, [visible, running]);
  useEffect(() => watch(''), [visible, run?.run_id]);
  const jobs = run?.jobs || [],
    done = jobs.filter((j) => j.status === 'finished').length;
  const selected = jobs.find((j) => j.job_id === peek);
  const failed = jobs.filter(
    (j) =>
      j.episode_uid &&
      j.metrics &&
      (!j.metrics.objective_success ||
        !j.metrics.harness_done ||
        j.metrics.false_positive ||
        j.metrics.infra_crash ||
        j.recovery_triggers ||
        j.metrics.lift_contact_steps),
  );
  const eye = (j: Job) => (
    <button className="eye" onClick={() => watch(j.job_id)}>
      <Eye size={13} />
      实时画面
    </button>
  );
  const counts = [
    jobs.filter((j) => j.status === 'queued').length,
    jobs.filter((j) => j.status === 'running').length,
    done,
    jobs.filter((j) => j.metrics?.objective_success).length,
    jobs.filter((j) => j.recovery_triggers > 0).length,
    jobs.filter((j) => j.metrics?.infra_crash).length,
  ];
  const wall = (j: Job) =>
    duration(
      (j.wall_clock_s || 0) +
        (connected && j.status === 'running' ? Math.max(0, Date.now() / 1000 - j.timestamp) : 0),
    );
  return (
    <section className="panel monitor">
      <div className="row cap">
        <h3>
          <Activity size={16} />
          批次监控
        </h3>
        <span className={connected ? 'good' : 'bad'}>● {connected ? '实时连接' : '正在连接'}</span>
      </div>
      <div className="pad">
        {run ? (
          <div className="row">
            <select aria-label="批次历史" value={run.run_id} onChange={(e) => select(e.target.value)}>
              {runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {labels[r.status]} · {r.run_id}
                </option>
              ))}
            </select>
            {running && (
              <button
                className="estop-button"
                onClick={() => send('runs/' + run.run_id + '/cancel').catch((e) => fail(message(e)))}
              >
                <Square size={10} /> 终止
              </button>
            )}
          </div>
        ) : (
          <div className="row">
            <b>等待提交批次</b>
            <span className="muted">暂无运行中的任务</span>
          </div>
        )}
        {error && <p className="bad">{error}</p>}
        <div className="stats">
          {['排队', '运行中', '已完成', '原生成功', '触发恢复', '崩溃'].map((k, i) => (
            <div key={k}>
              <strong>{counts[i]}</strong>
              {k}
            </div>
          ))}
        </div>
        {visible && run && selected && (
          <LiveTaskWatchDrawer
            key={run.run_id + peek}
            rid={run.run_id}
            job={selected}
            jobs={jobs}
            close={() => watch('')}
            replay={replay}
          />
        )}
        {run && (
          <ExportPack
            compact
            ids={failed.map((j) => j.episode_uid)}
            title={'导出本批失败 / 异常包 · ' + failed.length}
          />
        )}
        <div className="line">
          <div style={{ width: (jobs.length ? (100 * done) / jobs.length : 0) + '%' }} />
        </div>
        {run && (
          <>
            <div className="row minor">
              <b>Worker 槽位</b>
              {done} / {jobs.length}
            </div>
            <div className="slots">
              {Array.from({ length: run.num_workers }, (_, i) => {
                const j = jobs.find((j) => j.job_id === run.workers[i]);
                return (
                  <div key={i} className={j ? 'working' : ''}>
                    <div className="row">
                      <code>W{String(i + 1).padStart(2, '0')}</code>
                      {j && eye(j)}
                    </div>
                    <b>{j?.state_id || (j ? '准备中' : '空闲')}</b>
                    <small>{j ? j.benchmark + ' #' + j.task_id + ' · ' + wall(j) : '—'}</small>
                  </div>
                );
              })}
            </div>
          </>
        )}
        {!run && (
          <div className="standby">
            <Activity size={24} />
            <div>
              <b>Worker 待命</b>
              <p>勾选任务并启动后，在这里跟踪每个进程的状态与耗时。</p>
            </div>
          </div>
        )}
        <div className="row minor">
          <b>{run ? '子任务进度' : '最近任务回放'}</b>
          <Film size={14} />
        </div>
        <div className="joblist">
          {jobs.map((j) => (
            <div key={j.job_id} className="row job">
              <div>
                <b>
                  {j.benchmark} #{j.task_id} · EP{j.episode_idx}
                </b>
                <small>
                  {j.state_id || labels[j.status]} · {j.llm_calls || 0} LLM
                </small>
              </div>
              <div>
                <b>{wall(j)}</b>
                <small>仿真 {(j.sim_time_s || 0).toFixed(1)}s</small>
              </div>
              {!j.metrics && ['queued', 'running'].includes(j.status) ? (
                eye(j)
              ) : (
                <button
                  title={j.metrics?.reason}
                  className={j.metrics ? (j.metrics.objective_success ? 'good' : 'bad') : ''}
                  disabled={!j.metrics || !j.episode_uid}
                  onClick={() => replay(j.episode_uid)}
                >
                  {j.metrics
                    ? j.metrics.infra_crash
                      ? '崩溃'
                      : j.metrics.objective_success
                        ? '成功'
                        : '失败'
                    : labels[j.status]}
                  {j.metrics && j.episode_uid && <small>回放 ↗</small>}
                </button>
              )}
            </div>
          ))}
          {!run &&
            recent.map((s) => (
              <button key={s.episode_uid} className="row job" onClick={() => replay(s.episode_uid)}>
                <div>
                  <b>
                    {s.benchmark} #{s.task_id}{' '}
                    <span className={s.objective_success ? 'good' : 'bad'}>
                      {s.objective_success ? '成功' : '失败'}
                    </span>
                  </b>
                  <small>{s.instruction || s.job_id}</small>
                </div>
                <span>回放 ↗</span>
              </button>
            ))}
        </div>
        {!!run?.stderr_tail.length && (
          <details>
            <summary>进程日志</summary>
            <pre>{run.stderr_tail.join('\n')}</pre>
          </details>
        )}
      </div>
    </section>
  );
}
