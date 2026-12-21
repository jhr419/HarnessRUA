import type { EpisodeListItem } from '../types/protocol';
import { useState, useEffect } from 'react';
import { ChevronDown, Search, Play, ScanLine, Layers, SlidersHorizontal } from 'lucide-react';
import { api } from '../utils/api';
import { Effort, send, message, type Mode, type Hub } from '../system';
import BatchRunMonitor from './BatchRunMonitor';
type Task = {
  task_id: number;
  instruction: string;
  num_init_states: number;
  latest: EpisodeListItem | null;
};
type Suite = { benchmark: string; available: boolean; tasks: Task[] };
type Env = { env: string; suites: Suite[]; available: boolean };
const pilot: Record<string, number[]> = {
  libero_spatial: [0, 1],
  libero_object: [2, 6],
  libero_goal: [0, 3, 7],
  libero_10: [0],
};
const key = (s: Suite, t: Task) => s.benchmark + '/' + t.task_id;
const flags = {
  foresight: '前瞻冲突评估',
  dynamic_review: '动态场景复核',
  skills_enabled: 'Skills 策略',

  resume: '断点续跑',
  retry_crashes: '重试崩溃任务',
};
const sizeFields = {
  num_workers: '并行 Worker',
  episodes_per_task: '每任务集数',
  seed: '初始 Seed',
  episode_idx: '起始初态',
  num_gpus: 'GPU 数量',
  max_turns: '最大轮数',
  horizon: '步数上限',
};

export default function TaskLauncherView({
  hub,
  live,
  replay,
  visible,
}: {
  hub: Hub;
  live: (m: Mode) => void;
  replay: (id: string) => void;
  visible: boolean;
}) {
  const [catalog, setCatalog] = useState<Env[]>([]),
    [env, setEnv] = useState('libero');
  const [selected, pick] = useState<string[]>([]),
    [q, search] = useState(''),
    [current, focus] = useState('');
  const [name, rename] = useState(''),
    [pid, profile] = useState(''),
    [model, setModel] = useState(''),
    [effort, setEffort] = useState<string | null | undefined>(undefined);
  const [busy, setBusy] = useState(''),
    [error, fail] = useState(''),
    [revision, reload] = useState(0),
    [rid, monitor] = useState('');
  const [size, setSize] = useState({
    num_workers: 1,
    episodes_per_task: 1,
    seed: 0,
    episode_idx: 0,
    num_gpus: '',
    max_turns: 40,
    horizon: 3000,
  });
  const [toggles, set] = useState({
    foresight: true,
    dynamic_review: true,
    skills_enabled: true,

    resume: false,
    retry_crashes: false,
  });
  const [policy, setPolicy] = useState('all');
  const [perception, sense] = useState('gt');
  const provider =
    hub.profiles.find((p) => p.profile_id === (pid || hub.active_profile_id)) || hub.profiles[0];
  useEffect(() => {
    const ctl = new AbortController();
    api<{ environments: Env[] }>('/api/v2/catalog/tasks', { signal: ctl.signal })
      .then(({ environments }) => {
        setCatalog(environments);
        if (!environments.some((e) => e.env === 'libero' && e.available)) setEnv('mujoco_stub');
      })
      .catch((e) => {
        if (!ctl.signal.aborted) fail(message(e));
      });
    return () => ctl.abort();
  }, [revision]);
  const suites = catalog.find((e) => e.env === env)?.suites.filter((s) => s.available) || [];
  const all = suites.flatMap((s) => s.tasks.map((t) => ({ s, t, k: key(s, t) })));
  const chosen = all.filter((x) => selected.includes(x.k));
  const active = current === '-' ? '' : current || suites[0]?.benchmark;
  function choose(id: string) {
    profile(id);
    setModel('');
    setEffort(undefined);
  }
  function switchEnv(id: string) {
    setEnv(id);
    focus('');
    search('');
    pick([]);
    choose(
      id === 'mujoco_stub' ? hub.profiles.find((p) => p.llm_backend === 'scripted')?.profile_id || '' : '',
    );
  }
  function preset(which: string) {
    const ids = all
      .filter(({ s, t }) =>
        which === 'suite'
          ? s.benchmark === active
          : which === 'failed'
            ? t.latest && !t.latest.objective_success
            : which === 'pilot'
              ? pilot[s.benchmark]?.includes(t.task_id)
              : which === 'all' && pilot[s.benchmark],
      )
      .map((x) => x.k);
    pick(which === 'suite' ? [...new Set([...selected, ...ids])] : ids);
  }
  async function launch(debug: boolean) {
    setBusy(debug ? 'debug' : 'run');
    fail('');
    const { episode_idx, seed, episodes_per_task, num_gpus, num_workers, max_turns, horizon } = size;
    const { resume, retry_crashes, ...strategy } = toggles;
    const opts = {
      ...strategy,
      video_policy: policy,
      save_video: policy !== 'none',
      perception_mode: perception,
      profile_id: provider.profile_id,
      model: model.trim() || provider.model,
      reasoning_effort: effort === undefined ? provider.reasoning_effort : effort,
      max_turns,
      horizon,
    };
    const jobs = chosen.map(({ s, t }) => ({
      env,
      benchmark: s.benchmark,
      task_id: t.task_id,
      seed,
      episode_idx,
    }));
    try {
      if (debug) live(await send<Mode>('live/attach', { mode: 'harness', ...opts, ...jobs[0] }));
      else {
        const run = await send<{ run_id: string }>('runs', {
          ...opts,
          run_name: name,
          jobs: jobs.map((j) => ({ ...j, episodes_per_task })),
          num_workers,
          num_gpus: num_gpus === '' ? null : Number(num_gpus),
          resume,
          retry_crashes,
        });
        monitor(run.run_id);
      }
    } catch (e) {
      fail(message(e));
    } finally {
      setBusy('');
    }
  }
  const total = chosen.length * size.episodes_per_task;
  const field = (k: keyof typeof size) => (
    <label key={k}>
      {sizeFields[k]}
      <input
        type="number"
        min={['episode_idx', 'seed', 'num_gpus'].includes(k) ? 0 : 1}
        placeholder="自动"
        value={size[k]}
        onChange={(e) =>
          setSize({ ...size, [k]: k === 'num_gpus' ? e.target.value : Number(e.target.value) })
        }
      />
    </label>
  );
  return (
    <main className="sys">
      <div className="row sys-title">
        <div>
          <span className="eyebrow">SIMULATION / LAUNCH</span>
          <h1>仿真运行台</h1>
        </div>
        <span className="muted">
          已选 <b>{chosen.length}</b> 个任务　·　{total} 集　·　实际 {Math.min(total, size.num_workers)}{' '}
          Worker
        </span>
      </div>
      <div className="launch-grid">
        <section className="panel picker">
          <div className="row cap">
            <h3>
              <Layers size={16} />
              任务目录
            </h3>
            <div className="chips">
              {['libero', 'mujoco_stub'].map((id) => (
                <button
                  key={id}
                  disabled={!catalog.some((c) => c.env === id && c.available)}
                  aria-pressed={id === env}
                  onClick={() => switchEnv(id)}
                >
                  {id === 'libero' ? 'LIBERO' : 'MuJoCo Stub'}
                </button>
              ))}
            </div>
          </div>
          <div className="pad">
            <label className="search">
              <Search size={15} />
              <input value={q} placeholder="搜索任务指令或套件" onChange={(e) => search(e.target.value)} />
            </label>
            <div className="presets">
              {[
                ['suite', '当前套件全选'],
                ...(env === 'libero'
                  ? [
                      ['pilot', '8-Task Pilot'],
                      ['all', '40-Task 全集'],
                    ]
                  : []),
                ['failed', '上次失败'],
                ['none', '清空'],
              ].map(([k, v]) => (
                <button key={k} onClick={() => preset(k)}>
                  {v}
                </button>
              ))}
            </div>
          </div>
          <div className="catalog">
            {!catalog.length && <p>正在读取任务目录…</p>}
            {suites.map((s) => {
              const rows = s.tasks.filter((t) =>
                (s.benchmark + ' ' + t.instruction).toLowerCase().includes(q.toLowerCase().trim()),
              );
              const open = s.benchmark === active || !!q;
              return (
                rows.length > 0 && (
                  <div key={s.benchmark}>
                    <button
                      className="row suite"
                      aria-expanded={open}
                      onClick={() => focus(open ? '-' : s.benchmark)}
                    >
                      <ChevronDown size={14} />
                      {s.benchmark}
                      <span>
                        {s.tasks.filter((t) => selected.includes(key(s, t))).length} / {s.tasks.length}
                      </span>
                    </button>
                    {open &&
                      rows.map((t) => {
                        const k = key(s, t),
                          on = selected.includes(k);
                        return (
                          <label key={k} className={'task ' + (on ? 'picked' : '')}>
                            <input
                              type="checkbox"
                              checked={on}
                              onChange={() => pick(on ? selected.filter((i) => i !== k) : [...selected, k])}
                            />
                            <code>#{t.task_id}</code>
                            <span>
                              {t.instruction}
                              <small>
                                {t.num_init_states} 个初态　
                                <span
                                  className={t.latest ? (t.latest.objective_success ? 'good' : 'bad') : ''}
                                >
                                  {!t.latest ? '未运行' : t.latest.objective_success ? '成功' : '失败'}
                                </span>
                              </small>
                            </span>
                          </label>
                        );
                      })}
                  </div>
                )
              );
            })}
            {q &&
              !all.some(({ s, t }) =>
                (s.benchmark + ' ' + t.instruction).toLowerCase().includes(q.toLowerCase()),
              ) && <p>没有匹配的任务</p>}
          </div>
        </section>
        <section className="panel config">
          <div className="row cap">
            <h3>
              <SlidersHorizontal size={16} />
              执行编排
            </h3>
            <code>{total} EP</code>
          </div>
          <div className="form pad">
            <label>
              批次名称
              <input
                placeholder="可选，自动生成时间戳"
                value={name}
                onChange={(e) => rename(e.target.value)}
              />
            </label>
            <div className="pair">
              {field('num_workers')}
              {field('episodes_per_task')}
              {field('seed')}
              {field('episode_idx')}
            </div>
            {size.num_workers > 64 && (
              <p className="muted">高并发会增加内存、显存与模型请求量。请检查机器资源和账户限流。</p>
            )}
            <details>
              <summary>GPU 与执行预算</summary>
              <div className="triple">
                {field('num_gpus')}
                {field('max_turns')}
                {field('horizon')}
              </div>
            </details>
            <label>
              模型配置
              <select value={provider.profile_id} onChange={(e) => choose(e.target.value)}>
                {hub.profiles.map((p) => (
                  <option key={p.profile_id} value={p.profile_id}>
                    {p.name}
                    {p.profile_id === hub.active_profile_id ? ' · 默认' : ''}
                  </option>
                ))}
              </select>
            </label>
            <label>
              本次模型
              <input
                value={model}
                placeholder={provider.model || '通道默认模型'}
                onChange={(e) => setModel(e.target.value)}
              />
            </label>
            <label>推理强度</label>
            <Effort value={effort === undefined ? provider.reasoning_effort : effort} change={setEffort} />
            <div className="row">
              <span>感知模式</span>
              <div className="chips">
                {['gt', 'obs'].map((id) => (
                  <button key={id} aria-pressed={id === perception} onClick={() => sense(id)}>
                    {id === 'gt' ? 'GT 真值' : 'OBS 观测'}
                  </button>
                ))}
              </div>
            </div>
            <label>
              视频落盘策略
              <select value={policy} onChange={(e) => setPolicy(e.target.value)}>
                <option value="all">保留全部视频（默认）</option>
                <option value="failures_or_recovery">仅保留失败与含恢复视频</option>
                <option value="none">仅实时预览，不录 MP4</option>
              </select>
            </label>
            <div className="pair toggles">
              {(Object.keys(flags) as (keyof typeof flags)[]).map((k) => (
                <label key={k}>
                  <input
                    type="checkbox"
                    checked={toggles[k]}
                    onChange={(e) =>
                      set({
                        ...toggles,
                        [k]: e.target.checked,
                        ...(k === 'resume' && !e.target.checked
                          ? { retry_crashes: false }
                          : k === 'retry_crashes' && e.target.checked
                            ? { resume: true }
                            : {}),
                      })
                    }
                  />
                  {flags[k]}
                </label>
              ))}
            </div>
            {error && (
              <p className="bad" role="alert">
                {error}
              </p>
            )}
            <button
              className="primary-button action"
              disabled={!total || !!busy || size.num_workers < 1 || !Number.isInteger(size.num_workers)}
              onClick={() => launch(false)}
            >
              <Play size={15} />
              {busy === 'run' ? '正在提交…' : '启动仿真运行'}
              {total > 0 && ' · ' + total + ' 集'}
            </button>
            {size.episode_idx !== 0 && <small>单步断点仅支持初态 0</small>}
            <button
              className="secondary-button action"
              title="仅支持单个任务、初态 0"
              disabled={chosen.length !== 1 || !!busy || size.episode_idx !== 0}
              onClick={() => launch(true)}
            >
              <ScanLine size={15} />
              {busy === 'debug' ? '等待断点就绪…' : '以单步断点模式启动'}
            </button>
          </div>
        </section>
        <BatchRunMonitor
          recent={all
            .flatMap((x) => (x.t.latest ? [x.t.latest] : []))
            .sort((a, b) => String(b.started_at).localeCompare(String(a.started_at)))
            .slice(0, 5)}
          visible={visible}
          current={rid}
          replay={replay}
          onFinish={() => reload((x) => x + 1)}
        />
      </div>
    </main>
  );
}
