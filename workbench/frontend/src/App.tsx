import { lazy, Suspense, useEffect, useState } from 'react';
import { Activity, Film, Radio, Rocket, Settings2, ChevronDown } from 'lucide-react';
import { api } from './utils/api';
import { send, message, type Mode, type Hub } from './system';

const Launch = lazy(() => import('./components/TaskLauncherView'));
const Models = lazy(() => import('./components/ModelAuthHubView'));
const Replay = lazy(() => import('./ReplayView'));
const Live = lazy(() => import('./components/live/LiveDebugView'));
const tabs = [
  ['launch', '仿真运行台', Rocket],
  ['replay', '任务回放库', Film],
  ['live', '单步断点联调', Radio],
  ['models', '模型与鉴权', Settings2],
] as const;

export default function App() {
  const [mode, setMode] = useState<Mode | null>(null),
    [error, setError] = useState('');
  const [hub, setHub] = useState<Hub>({ profiles: [], backends: [], active_profile_id: '' });
  const [uid, setUid] = useState(new URLSearchParams(location.search).get('episode'));
  const [view, setView] = useState<string>(uid ? 'replay' : '');
  const active = hub.profiles.find((p) => p.profile_id === hub.active_profile_id);
  const backend = hub.backends.find((b) => b.backend === active?.llm_backend);
  const ok =
    active?.llm_backend === 'api'
      ? active.has_api_key
      : backend?.installed && ['logged_in', 'configured', 'not_applicable'].includes(backend.auth_state);
  async function refresh(force = false) {
    const next = await api<Hub>('/api/v2/providers/status' + (force ? '?refresh=true' : ''));
    setHub(next);
    setError('');
    return next;
  }
  useEffect(() => {
    api<Mode>('/api/v2/mode')
      .then((m) => {
        setMode(m);
        setView((v) => v || (m.has_harness_runner ? 'launch' : 'replay'));
        if (m.has_harness_runner) void refresh().catch((e) => setError(message(e)));
      })
      .catch((e) => setError(message(e)));
  }, []);
  useEffect(() => {
    document.title = 'HarnessRUA · ' + (tabs.find((t) => t[0] === view)?.[1] || 'System');
  }, [view]);
  function go(tab: string, id?: string) {
    if (view === 'replay') setUid(new URLSearchParams(location.search).get('episode'));
    if (id) setUid(id);
    if (tab !== 'replay') history.replaceState(null, '', location.pathname);
    setError('');
    setView(tab);
  }
  async function attach(demo: boolean) {
    try {
      setMode(await send<Mode>(demo ? 'live/attach' : 'live/detach', demo ? { mode: 'demo' } : {}));
      setError('');
    } catch (e) {
      setError(message(e));
    }
  }
  const ready = mode?.has_harness_runner;
  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="/">
          <span className="brand-mark">
            <Activity size={21} />
          </span>
          <span>
            Harness<b>RUA</b>
            <small>v0.1</small>
          </span>
        </a>
        <nav className="mode-nav">
          {tabs.map(([id, title, Icon]) => (
            <button
              key={id}
              className={view === id ? 'mode-active' : ''}
              disabled={!ready && id === 'launch'}
              onClick={() => go(id)}
              aria-pressed={view === id}
            >
              <Icon size={15} />
              {title}
            </button>
          ))}
        </nav>
        <button className="account" onClick={() => go('models')} title={active?.name}>
          <i className={ok ? 'on' : ''} />
          <span>{active?.model || active?.name || (ready ? '正在检测' : '本地回放')}</span>
          <ChevronDown size={13} />
        </button>
      </header>
      {error && (
        <div role="alert" className="error-banner">
          {error}
          <button onClick={() => location.reload()}>重连</button>
        </div>
      )}
      <Suspense fallback={<div className="empty">正在加载工作台…</div>}>
        {ready && hub.profiles.length > 0 && (
          <div hidden={view !== 'launch'}>
            <Launch
              hub={hub}
              visible={view === 'launch'}
              live={(m) => {
                setMode(m);
                go('live');
              }}
              replay={(id) => go('replay', id)}
            />
          </div>
        )}
        {view === 'models' &&
          (ready ? (
            <Models hub={hub} refresh={refresh} />
          ) : (
            <div className="empty">仅回放模式，请通过 --harness-dir 指定 Harness 仓库后启动。</div>
          ))}
        {view === 'replay' && <Replay initial={uid} />}
        {view === 'live' && (
          <main className="main-content">
            <div className="row strip panel">
              <strong>
                {mode?.live_target_kind === 'harness_ipc'
                  ? '真实仿真 · ' + mode.live_env + ' IPC'
                  : mode?.has_live_target
                    ? '内置离线 Demo'
                    : '未连接断点目标'}
              </strong>
              <div className="row">
                {ready && (
                  <button className="secondary-button" onClick={() => go('launch')}>
                    切换仿真任务
                  </button>
                )}
                {mode?.live_target_kind !== 'demo' && (
                  <button className="secondary-button" onClick={() => attach(true)}>
                    挂载离线 Demo
                  </button>
                )}
                {mode?.has_live_target && (
                  <button className="estop-button" onClick={() => attach(false)}>
                    断开
                  </button>
                )}
              </div>
            </div>
            {mode?.has_live_target ? (
              <Live key={mode.live_target_kind} />
            ) : (
              <section className="empty">
                <Radio size={32} />
                <h1>选择一个断点目标</h1>
                <p>在运行台勾选一个任务启动断点调试，或挂载内置 Demo。</p>
              </section>
            )}
          </main>
        )}
      </Suspense>
    </div>
  );
}
