import { useCallback, useEffect, useMemo, useState } from 'react';
import type { LiveSessionSnapshot, WorkbenchManifest } from '../../types/protocol';
import { record } from '../../utils/records';
import { api } from '../../utils/api';
import { schemaDefault, validateSchema } from '../../utils/schema';
import SchemaFields from './SchemaFields';
import JsonBlock from '../JsonBlock';
interface Props { manifest: WorkbenchManifest; snapshot: LiveSessionSnapshot; connected: boolean; onResult: () => void }
export default function ManualToolSandbox({ manifest, snapshot, connected, onResult }: Props) {
  const [name, setName] = useState(manifest.tools[0]?.name || '');
  const [rawMode, setRawMode] = useState(false);
  const [invalidFields, setInvalidFields] = useState<string[]>([]);
  const validity = useCallback((path: string, valid: boolean) => setInvalidFields(previous => valid ? previous.includes(path) ? previous.filter(item => item !== path) : previous : previous.includes(path) ? previous : [...previous, path]), []);
  const [args, setArgs] = useState<unknown>({});
  const [bypass, setBypass] = useState(false), [busy, setBusy] = useState(false);
  const [result, setResult] = useState<unknown>(null), [error, setError] = useState('');
  const tool = manifest.tools.find(item => item.name === name);
  useEffect(() => { setArgs(tool ? schemaDefault(tool.parameters, tool.parameters) || {} : {}); setResult(null); setError(''); setInvalidFields([]); setRawMode(false); }, [tool]);
  const allowed = manifest.states.find(state => state.state_id === snapshot.state_id)?.allowed_tools || [];
  const gate = record(snapshot.gate);
  const paused = snapshot.status === 'paused' && gate.waiting === true && !snapshot.estop && !gate.manual_active;
  const errors = useMemo(() => tool ? [...(args === null || typeof args !== 'object' || Array.isArray(args) ? ['顶层参数必须为 JSON 对象'] : []), ...validateSchema(args, tool.parameters, tool.parameters)] : [], [args, tool]);
  const enabled = connected && paused && !busy && !!tool && !errors.length && !invalidFields.length && (bypass || allowed.includes(name));
  async function invoke() {
    if (!enabled || !tool) return;
    setBusy(true); setError(''); setResult(null);
    try { setResult(await api('/api/v2/live/tools/invoke', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name, arguments: args, bypass_state_guard: bypass }) })); onResult(); }
    catch (reason) { setError(reason instanceof Error ? reason.message : '工具调用失败'); }
    finally { setBusy(false); }
  }
  return <section className="manual-sandbox panel"><div className="section-heading"><div><span className="eyebrow">MANUAL TOOL SANDBOX</span><h3>手动工具沙盒</h3></div><span className="count">{manifest.tools.length}</span></div>
    <div className="sandbox-body"><label className="schema-field">工具<select aria-label="选择手动工具" value={name} disabled={busy} onChange={event => setName(event.currentTarget.value)}>{manifest.tools.map(item => <option key={item.name} value={item.name}>{item.name}{allowed.includes(item.name) ? '' : ' · 当前状态未授权'}</option>)}</select></label>
      {tool && <><p className="muted">{tool.description}</p><label className="follow-toggle"><input type="checkbox" checked={rawMode} onChange={event => { setRawMode(event.currentTarget.checked); setInvalidFields([]); }} />完整 JSON 参数模式</label><SchemaFields key={String(rawMode)} schema={rawMode ? {} : tool.parameters} root={tool.parameters} value={args} onChange={setArgs} onValidity={validity} /><details><summary>参数 JSON / Schema</summary><JsonBlock value={args} /><JsonBlock value={tool.parameters} /></details></>}
      <label className="follow-toggle"><input type="checkbox" checked={bypass} disabled={busy} onChange={event => setBypass(event.currentTarget.checked)} />bypass_state_guard · 绕过状态白名单</label>
      <p className="muted">仅已停稳的暂停状态可调用。参数、工作空间与急停检查仍由后端执行。</p>
      {errors.length > 0 && <ul className="schema-errors">{errors.slice(0, 6).map((message, index) => <li key={index}>{message}</li>)}</ul>}
      <button className="primary-button" disabled={!enabled} onClick={() => { void invoke(); }}>{busy ? '调用中…' : '调用工具'}</button>
      {!paused && <small className="sandbox-status">执行线程尚未停稳或当前处于急停状态</small>}
      {error && <p role="alert" className="failure-message">{error}</p>}{result !== null && <><h3>工具返回</h3><JsonBlock value={result} /></>}
    </div></section>;
}
