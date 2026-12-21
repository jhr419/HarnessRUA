import { useId } from 'react';
import type { WorkbenchManifest } from '../types/protocol';
import { objectRows, worldSnapshot } from '../utils/inspector';
import { record, text } from '../utils/records';
import { stateColor } from '../utils/presentation';
import JsonBlock from './JsonBlock';
interface Props { manifest: WorkbenchManifest; stateId: string; snapshot: unknown; onState?: (stateId: string) => void }
export default function WorldSnapshotPanel({ manifest, stateId, snapshot, onState }: Props) {
  const marker = useId().replace(/:/g, '');
  const world = worldSnapshot(snapshot), objects = objectRows(world);
  const plan = Array.isArray(world.task_plan) ? world.task_plan : [];
  const current = manifest.states.find(state => state.state_id === stateId);
  const position = (index: number) => ({ x: index % 2 * 172 + 6, y: Math.floor(index / 2) * 66 + 12 });
  const vector = (value: number[] | null) => value ? value.map(x => x.toFixed(3)).join(', ') : '—';
  return <div className="world-panel"><h3>状态机与转移</h3>
    <div className="graph-wrap"><svg className="state-graph" viewBox={`0 0 350 ${Math.max(80, Math.ceil(manifest.states.length / 2) * 66 + 12)}`} aria-label="manifest 状态转移图" role="img">
      <defs><marker id={marker} markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6" fill="#8ca7b3" /></marker></defs>
      {manifest.states.flatMap((state, index) => state.transitions.map(target => {
        const targetIndex = manifest.states.findIndex(item => item.state_id === target); if (targetIndex < 0) return null;
        const from = position(index), to = position(targetIndex);
        if (targetIndex === index) return <path key={`${state.state_id}-${target}`} d={`M${from.x + 152},${from.y + 8} C${from.x + 172},${from.y - 8} ${from.x + 172},${from.y + 44} ${from.x + 152},${from.y + 26}`} fill="none" stroke="#9db3bd" markerEnd={`url(#${marker})`} />;
        const dx = to.x - from.x, dy = to.y - from.y;
        const edge = 1 / Math.max(Math.abs(dx) / 76, Math.abs(dy) / 17);
        return <line key={`${state.state_id}-${target}`} x1={from.x + 76 + dx * edge} y1={from.y + 17 + dy * edge} x2={to.x + 76 - dx * edge} y2={to.y + 17 - dy * edge} stroke="#9db3bd" strokeWidth="1" markerEnd={`url(#${marker})`} />;
      }))}
      {manifest.states.map((state, index) => { const point = position(index); return <g key={state.state_id}><rect x={point.x} y={point.y} width="152" height="34" rx="5" fill={state.state_id === stateId ? '#e3f4ee' : '#f3f6f8'} stroke={state.state_id === stateId ? '#509c88' : '#dbe5ea'} /><text x={point.x + 76} y={point.y + 21} textAnchor="middle" fill={stateColor(state.state_id, manifest)} fontSize="9">{state.is_checkpoint ? '★ ' : ''}{state.label || state.state_id}</text></g>; })}
    </svg></div>
    <div className="state-node-list">{manifest.states.map(state => <button key={state.state_id} className={state.state_id === stateId ? 'active' : ''} title={state.transitions.join(' → ')} onClick={() => onState?.(state.state_id)} disabled={!onState}>{state.is_checkpoint ? '★ ' : ''}{state.label || state.state_id}</button>)}</div>
    <h3>当前状态工具白名单</h3><div className="allowed-tools">{current?.allowed_tools.length ? current.allowed_tools.map(name => <code key={name}>{manifest.tools.find(tool => tool.name === name)?.name || name}</code>) : <span>无可用工具</span>}</div>
    <h3>任务计划 <small>{plan.filter(step => record(step).completed === true).length}/{plan.length}</small></h3>
    <ol className="task-steps">{plan.map((step, index) => { const item = record(step); return <li key={index} className={item.completed === true ? 'completed' : ''}><span>{item.completed === true ? '✓' : index + 1}</span><div><strong>{typeof step === 'string' ? step : text(item.action_desc) || text(item.step_id, `Step ${index + 1}`)}</strong><small>{[text(item.target_name), text(item.dest_name), text(item.direction)].filter(Boolean).join(' → ')}</small></div></li>; })}</ol>
    {!plan.length && <p className="inspector-empty">快照未记录 task_plan</p>}
    <h3>已感知物体 <small>{objects.length}</small></h3><div className="object-table-wrap"><table className="object-table"><thead><tr>{['object_id / label', 'xyz_world (m)', 'size_xyz (m)', 'status'].map(label => <th key={label}>{label}</th>)}</tr></thead><tbody>{objects.map(object => <tr key={object.id}><td><strong>{object.id}</strong><small>{object.label || '—'}</small></td><td>{vector(object.xyz)}</td><td>{vector(object.size)}</td><td>{object.status || '—'}</td></tr>)}</tbody></table></div>
    {!objects.length && <p className="inspector-empty">暂无登记物体</p>}
    <div className="verified-state">verified_done <strong>{world.verified_done === true ? '已验证' : world.verified_done === false ? '未验证' : '未记录'}</strong></div>
    <details><summary>完整 WorldState</summary><JsonBlock value={world} /></details>
  </div>;
}
