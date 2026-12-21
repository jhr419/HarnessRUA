import { api } from './utils/api';
export type Mode = {
  has_harness_runner: boolean;
  has_live_target: boolean;
  live_target_kind: string;
  live_env: string;
  output_root: string;
};
export type Profile = {
  profile_id: string;
  name: string;
  model: string;
  llm_backend: string;
  reasoning_effort: string | null;
  api_key_masked: string;
  has_api_key: boolean;
  base_url: string;
  llm_cli_bin: string;
  llm_cli_cmd: string;
  llm_cli_extra_args: string;
  timeout_s: number;
  llm_timeout_s: number;
  max_completion_tokens: number;
};
export type Backend = {
  backend: string;
  installed: boolean;
  auth_state: string;
  binary: string;
  version: string;
  sandbox_available: boolean;
  recommended_models: string[];
};
export type Hub = { profiles: Profile[]; backends: Backend[]; active_profile_id: string };
export function send<T>(path: string, data: unknown = {}, method = 'POST') {
  return api<T>('/api/v2/' + path, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
}
export function Effort({ value, change }: { value: string | null; change: (v: string | null) => void }) {
  return (
    <div className="chips effort">
      {['', 'low', 'medium', 'high', 'xhigh'].map((x) => (
        <button key={x} aria-pressed={x === (value || '')} onClick={() => change(x || null)}>
          {x || '默认'}
        </button>
      ))}
    </div>
  );
}
export function message(e: unknown) {
  return e instanceof Error ? e.message : String(e);
}
