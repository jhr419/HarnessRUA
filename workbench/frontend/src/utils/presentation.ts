import type { EpisodeListItem, SyncedEventRecord, WorkbenchManifest } from '../types/protocol.ts';
import { record, text } from './records.ts';
export type ResultStatus = 'SUCCESS' | 'FAILED' | 'FALSE_POS' | 'INFRA';
export function resultStatus(item: EpisodeListItem): ResultStatus {
  return item.infra_crash
    ? 'INFRA'
    : item.false_positive
      ? 'FALSE_POS'
      : item.objective_success
        ? 'SUCCESS'
        : 'FAILED';
}
export function duration(seconds: number): string {
  return seconds < 60
    ? `${seconds.toFixed(1)}s`
    : `${Math.floor(seconds / 60)}m ${Math.floor(seconds % 60)}s`;
}
export function eventKind(event: SyncedEventRecord): 'llm' | 'exception' | 'tool' | 'state' | 'event' {
  return event.type === 'LLMCallEvent' || event.type === 'LLMThinkingEvent'
    ? 'llm'
    : event.type === 'ExceptionEscalationEvent'
      ? 'exception'
      : event.type === 'ToolEvent'
        ? 'tool'
        : event.type === 'StateEnterEvent'
          ? 'state'
          : 'event';
}
export function eventTitle(event: SyncedEventRecord, manifest: WorkbenchManifest): string {
  const name = text(record(event.call).name);
  if (name) return manifest.tools.find((tool) => tool.name === name)?.name || name;
  if (event.type === 'StateEnterEvent') {
    const id = text(event.state_id);
    return manifest.states.find((state) => state.state_id === id)?.label || id;
  }
  return text(event.purpose) || text(event.reason) || event.type.replace(/Event$/, '');
}
export function stateColor(stateId: string, manifest: WorkbenchManifest, objectiveSuccess?: boolean): string {
  const spec = manifest.states.find((state) => state.state_id === stateId);
  if (spec?.color && /^#[a-f0-9]{3,8}$/i.test(spec.color)) return spec.color;
  if (spec?.is_terminal)
    return objectiveSuccess === undefined ? '#768696' : objectiveSuccess ? '#39a37b' : '#d55c62';
  if (spec?.is_recovery) return '#d89836';
  let hash = 0;
  for (const character of stateId) hash = (hash * 31 + character.charCodeAt(0)) >>> 0;
  return ['#368eaa', '#409eac', '#6388b7', '#538f83', '#7d8cad'][hash % 5];
}
