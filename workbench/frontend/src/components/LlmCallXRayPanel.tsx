import { useMemo, useState } from 'react';
import type { SyncedEventRecord } from '../types/protocol';
import { nearestLlmIndex, promptBlocks } from '../utils/inspector';
import { record, text } from '../utils/records';
import JsonBlock from './JsonBlock';
import ImageGallery from './ImageGallery';
interface Props { events: SyncedEventRecord[]; frame: number; active: number | null; onSelect: (index: number) => void; live?: boolean }
export default function LlmCallXRayPanel({ events, frame, active, onSelect, live = false }: Props) {
  const [follow, setFollow] = useState(true);
  const [manual, setManual] = useState<number | null>(null);
  const calls = useMemo(() => events.map((event, index) => ({ event, index })).filter(item => item.event.type === 'LLMCallEvent').sort((a, b) => a.event.event_index - b.event.event_index), [events]);
  const nearest = useMemo(() => nearestLlmIndex(events, frame, active), [events, frame, active]);
  const index = follow ? nearest : manual;
  const call = index !== null ? events[index] : null;
  const messages = Array.isArray(call?.messages) ? call.messages.map(record) : [];
  const count = calls.findIndex(item => item.index === index) + 1;
  return <div className="xray-panel">
    <label className="follow-toggle"><input type="checkbox" checked={follow} onChange={event => { setManual(index); setFollow(event.currentTarget.checked); }} /> {live ? '跟随实时调用' : '跟随视频定位 LLM 调用'}</label>
    <select className="llm-selector" aria-label="选择 LLM 调用" value={index ?? ''} onChange={event => { setManual(Number(event.currentTarget.value)); setFollow(false); }}>
      <option value="" disabled>尚未到达 LLM 调用</option>{calls.map(({ event, index }, ordinal) => <option key={index} value={index}>#{ordinal + 1} {text(event.purpose, 'LLM')} · F{event.video_frame_idx} · {Number(event.prompt_tokens || 0) + Number(event.completion_tokens || 0)} tok · {Number(event.latency_ms || 0).toFixed(0)}ms</option>)}
    </select>
    {call && index !== null ? <>
      <div className="xray-meta"><strong>#{count} {text(call.purpose, 'LLM')}</strong><span>Frame {call.video_frame_idx} · {Number(call.prompt_tokens || 0) + Number(call.completion_tokens || 0)} tok · {Number(call.latency_ms || 0).toFixed(0)}ms</span></div>
      <button className="secondary-button jump-call" onClick={() => { onSelect(index); setFollow(true); }}>{live ? '定位此次调用事件' : '视频跳至此次调用帧'}</button>
      <h3>实际视觉输入</h3><ImageGallery urls={call.resolved_image_urls} onInspect={() => { setManual(index); setFollow(false); }} />
      <h3>Prompt 上下文</h3>
      {messages.map((message, messageIndex) => message.role === 'system' ? <details className="prompt-system" key={messageIndex}><summary>System Prompt</summary><JsonBlock value={message.content} /></details>
        : <section key={messageIndex} className="prompt-message"><span className="prompt-role">{text(message.role, 'Content')}</span>{promptBlocks(message.content).map((block, blockIndex) => <div key={blockIndex} className={`prompt-block ${block.kind}`}><h4>{block.title}</h4>{block.kind === 'json' ? <JsonBlock value={block.content} /> : <pre>{String(block.content)}</pre>}</div>)}</section>)}
      {!messages.length && <p className="inspector-empty">该日志未记录完整 messages</p>}
      <h3>模型原始输出</h3><JsonBlock value={call.raw_response ?? null} label="模型原始响应" />
    </> : <p className="inspector-empty">{calls.length ? '当前游标之前尚无 LLM 调用，可在选择器中手动检查。' : '本次任务没有 LLM 调用记录。'}</p>}
  </div>;
}
