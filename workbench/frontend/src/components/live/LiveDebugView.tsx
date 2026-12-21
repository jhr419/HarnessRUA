import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ControlCommand, LiveSessionSnapshot, WorkbenchManifest } from '../../types/protocol';
import { api } from '../../utils/api';
import { record, text } from '../../utils/records';
import { createTimeSyncIndex, getContextFromIndex } from '../../utils/timeSync';
import InspectorPanel from '../InspectorPanel';
import PerceptionViewport from './PerceptionViewport';
import ManualToolSandbox from './ManualToolSandbox';
const controls: Array<[ControlCommand['command'], string]> = [['run', '运行'], ['pause', '暂停'], ['step_state', '单步状态'], ['step_tool', '单步工具'], ['reset', '重置'], ['estop', '急停'], ['clear_estop', '解除急停']];
export default function LiveDebugView() {
  const [manifest, setManifest] = useState<WorkbenchManifest | null>(null);
  const [snapshot, setSnapshot] = useState<LiveSessionSnapshot | null>(null);
  const [connected, setConnected] = useState(false), [error, setError] = useState('');
  const [revision, setRevision] = useState(0), [cameraRevision, setCameraRevision] = useState(0);
  const [selected, setSelected] = useState<number | null>(null), [pending, setPending] = useState(0);
  const sessionId = useRef('');
  useEffect(() => {
    const controller = new AbortController();
    let socket: WebSocket | null = null, timer = 0, delay = 500;
    setConnected(false); setError('');
    function accept(next: LiveSessionSnapshot) {
      if (controller.signal.aborted) return;
      if (sessionId.current !== next.session_id) { sessionId.current = next.session_id; setSelected(null); setCameraRevision(previous => previous + 1); }
      setSnapshot(next);
    }
    async function connect() {
      try {
        const [definition, initial] = await Promise.all([api<WorkbenchManifest>('/api/v2/live/manifest', { signal: controller.signal }), api<LiveSessionSnapshot>('/api/v2/live/state', { signal: controller.signal })]);
        if (controller.signal.aborted) return;
        setManifest(definition); accept(initial);
        const url = new URL('/ws/v2/live', window.location.href); url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
        socket = new WebSocket(url);
        socket.onopen = () => { if (!controller.signal.aborted) { setConnected(true); setError(''); delay = 500; } };
        socket.onmessage = event => { try { const next = JSON.parse(event.data) as LiveSessionSnapshot; if (next.protocol_version !== 2 || !Array.isArray(next.events) || typeof next.session_id !== 'string') throw new Error('实时协议不匹配'); accept(next); } catch { setError('实时快照解析失败'); socket?.close(); } };
        socket.onerror = () => { if (!controller.signal.aborted) setError('实时连接中断，正在重连…'); };
        socket.onclose = event => {
          if (controller.signal.aborted) return;
          setConnected(false); setError(event.code === 1008 ? '服务当前未挂载实时目标' : '实时连接已断开，正在重连…');
          if (event.code !== 1008) { timer = window.setTimeout(() => { void connect(); }, delay); delay = Math.min(delay * 2, 4000); }
        };
      } catch (reason) {
        if (!controller.signal.aborted) { setConnected(false); setError(reason instanceof Error ? reason.message : '实时服务不可用'); timer = window.setTimeout(() => { void connect(); }, delay); delay = Math.min(delay * 2, 4000); }
      }
    }
    void connect();
    return () => { controller.abort(); clearTimeout(timer); socket?.close(); };
  }, [revision]);
  const refreshCamera = useCallback(() => setCameraRevision(previous => previous + 1), []);
  async function control(command: ControlCommand['command']) {
    if (!connected) return;
    setPending(previous => previous + 1); setError('');
    try {
      const next = await api<LiveSessionSnapshot>('/api/v2/live/control', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ command }) });
      setSnapshot(next); refreshCamera();
      if (command === 'reset') { setSelected(null); setRevision(previous => previous + 1); }
    } catch (reason) { setError(reason instanceof Error ? reason.message : '控制失败'); }
    finally { setPending(previous => previous - 1); }
  }
  const events = snapshot?.events || [];
  const sync = useMemo(() => createTimeSyncIndex(events), [events]);
  const lastFrame = events.at(-1)?.video_frame_idx || 0;
  const frame = selected === null ? lastFrame : events[selected]?.video_frame_idx ?? lastFrame;
  const context = useMemo(() => getContextFromIndex(sync, frame, selected), [sync, frame, selected]);
  if (!manifest || !snapshot) return <div className="empty workspace-empty"><h1>正在连接实时目标…</h1>{error && <p role="alert">{error}</p>}<button className="secondary-button" onClick={() => setRevision(previous => previous + 1)}>重试连接</button></div>;
  const gate = record(snapshot.gate), parked = snapshot.status === 'paused' && gate.waiting === true && !gate.manual_active;
  function enabled(command: ControlCommand['command']) {
    if (!connected) return false;
    if (command === 'estop') return !snapshot!.estop;
    if (pending) return false;
    if (command === 'clear_estop') return snapshot!.estop;
    if (snapshot!.estop) return false;
    if (command === 'step_state' || command === 'step_tool') return parked;
    if (command === 'run') return parked;
    if (command === 'pause') return snapshot!.status === 'running';
    return true;
  }
  return <div className="live-workspace"><div className="live-heading"><div><span className="eyebrow">LIVE DEBUG SESSION</span><h1>实时断点调试</h1></div><div className={`live-status ${snapshot.estop ? 'estopped' : ''}`}><i />{connected ? snapshot.status : 'disconnected'} · {text(gate.mode)}</div></div>
    {error && <div role="alert" className="error-banner">{error}<button onClick={() => setRevision(previous => previous + 1)}>重新连接</button></div>}
    {snapshot.error && <div role="alert" className="failure-message">{snapshot.error}</div>}
    <section className="live-controls panel"><div className="control-buttons">{controls.map(([command, label]) => <button key={command} className={command === 'estop' ? 'estop-button' : command === 'run' ? 'primary-button' : 'secondary-button'} disabled={!enabled(command)} onClick={() => { void control(command); }}>{label}</button>)}</div><div className="gate-readout"><span>当前状态 <strong>{manifest.states.find(state => state.state_id === snapshot.state_id)?.label || snapshot.state_id || '—'}</strong></span><span>断点 <code>{[text(record(gate.boundary).kind, '—'), text(record(gate.boundary).state_id), text(record(gate.boundary).tool_name)].filter(Boolean).join(' · ')}</code></span><span>{gate.waiting ? '执行线程已停稳' : '执行中 / 正在停稳'}</span><span>Event #{snapshot.event_index}</span></div></section>
    <div className="live-grid"><div className="live-primary"><PerceptionViewport manifest={manifest} revision={cameraRevision} connected={connected} /><ManualToolSandbox key={snapshot.session_id} manifest={manifest} snapshot={snapshot} connected={connected} onResult={refreshCamera} /></div>
      <div>{selected !== null && <div className="history-note">正在检查历史事件，不改变执行状态<button onClick={() => setSelected(null)}>跟随最新</button></div>}<InspectorPanel live key={snapshot.session_id} manifest={manifest} events={events} frame={frame} active={selected ?? events.length - 1} stateId={selected === null ? snapshot.state_id || '' : text(context.latestStateEvent?.state_id, snapshot.state_id || '')} snapshot={selected === null ? snapshot.world : context.latestStateEvent?.snapshot} onSelect={setSelected} /></div></div>
  </div>;
}
