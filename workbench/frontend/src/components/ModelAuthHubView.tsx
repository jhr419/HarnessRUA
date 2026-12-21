import { useState } from 'react';
import { RefreshCw, Plus, Check, Copy, Trash2, Zap } from 'lucide-react';
import { send, Effort, message, type Hub, type Profile } from '../system';
const channels = ['api', 'codex-cli', 'claude-cli', 'gemini-cli', 'custom-cli', 'scripted'];
const auth: Record<string, string> = {
  logged_in: '已登录',
  configured: '已配置',
  unknown: '状态未知',
  logged_out: '未登录',
  unconfigured: '未配置',
};
type Props = { hub: Hub; refresh: (force?: boolean) => Promise<Hub> };
export default function ModelAuthHubView({ hub, refresh }: Props) {
  const [draft, edit] = useState<Profile | null>(null),
    [key, setKey] = useState(''),
    [clear, wipe] = useState(false);
  const [note, show] = useState(''),
    [busy, wait] = useState(false),
    [login, guide] = useState({ backend: '', command: '' });
  const p = draft || hub.profiles.find((x) => x.profile_id === hub.active_profile_id);
  if (!p) return <div className="empty">读取模型配置…</div>;
  const pid = p.profile_id,
    api = p.llm_backend === 'api',
    base = 'providers/profiles';
  const change = (patch: Partial<Profile>) => edit({ ...p, ...patch });
  function select(next: Profile) {
    edit(next);
    wipe(false);
    setKey('');
    show('');
  }
  const payload = { ...p, ...(api && key ? { api_key: key } : {}), clear_api_key: clear };
  async function act(fn: () => Promise<void>) {
    wait(true);
    show('');
    try {
      await fn();
    } catch (e) {
      show(message(e));
    } finally {
      wait(false);
    }
  }
  async function update(id?: string) {
    const data = await refresh();
    select(data.profiles.find((x) => x.profile_id === (id || data.active_profile_id))!);
  }
  const fields = (keys: (keyof Profile)[], names: string[]) =>
    keys.map((k, i) => (
      <label key={k}>
        {names[i]}
        <input
          type={typeof p[k] === 'number' ? 'number' : 'text'}
          value={String(p[k] ?? '')}
          onChange={(e) =>
            change({ [k]: typeof p[k] === 'number' ? Number(e.target.value) : e.target.value })
          }
        />
      </label>
    ));
  async function assist(backend: string, launch_terminal = false) {
    const r = await send<{ command: string }>('providers/cli-login-assist', { backend, launch_terminal });
    guide({ backend, command: r.command });
  }
  return (
    <main className="sys">
      <div className="row sys-title">
        <div>
          <span className="eyebrow">MODELS / AUTHENTICATION</span>
          <h1>模型与鉴权</h1>
        </div>
        <button
          className="secondary-button"
          disabled={busy}
          onClick={() =>
            act(async () => {
              await refresh(true);
              show('已重新检测登录状态');
            })
          }
        >
          <RefreshCw size={14} /> 重新检测
        </button>
      </div>
      <div className="health">
        {hub.backends
          .filter((b) => b.backend !== 'scripted')
          .map((b) => {
            const ok =
              b.backend === 'api'
                ? hub.profiles.some((x) => x.has_api_key)
                : ['logged_in', 'configured'].includes(b.auth_state);
            return (
              <article className="panel pad" key={b.backend}>
                <div className="row">
                  <b>{b.backend === 'api' ? 'Compatible API' : b.backend}</b>
                  <span className={ok ? 'good' : 'muted'}>
                    ●{' '}
                    {b.backend === 'api'
                      ? ok
                        ? '已配置'
                        : '未配置'
                      : b.installed
                        ? auth[b.auth_state]
                        : '未安装'}
                  </span>
                </div>
                <code title={b.binary}>
                  {b.binary || (b.backend === 'api' ? 'OpenAI compatible' : '—')}
                </code>
                <small>
                  {b.version ? 'v' + b.version + ' · ' : ''}
                  {b.sandbox_available ? '沙箱就绪' : '沙箱不可用'}
                </small>
                {!ok && b.installed && ['codex-cli', 'gemini-cli', 'claude-cli'].includes(b.backend) && (
                  <button onClick={() => act(() => assist(b.backend))}>登录引导 ↗</button>
                )}
              </article>
            );
          })}
      </div>
      {login.command && (
        <div className="row panel pad">
          <code>{login.command}</code>
          <div className="row">
            <button onClick={() => act(() => navigator.clipboard.writeText(login.command))}>
              复制命令
            </button>
            <button onClick={() => act(() => assist(login.backend, true))}>打开本机终端</button>
          </div>
        </div>
      )}
      <div className="models">
        <section className="panel">
          <div className="row cap">
            <h3>连接配置</h3>
            <button
              onClick={() =>
                select({
                  ...(hub.profiles.find((x) => x.llm_backend === 'api') || p),
                  name: '新配置',
                  profile_id: '',
                  llm_backend: 'api',
                  has_api_key: false,
                  api_key_masked: '',
                  base_url: '',
                  model: '',
                })
              }
            >
              <Plus size={15} /> 新建
            </button>
          </div>
          {hub.profiles.map((x) => (
            <button
              key={x.profile_id}
              className={'profile ' + (pid === x.profile_id ? 'picked' : '')}
              onClick={() => select(x)}
            >
              <b>
                {x.name} {x.profile_id === hub.active_profile_id && <em>默认</em>}
              </b>
              <small>{x.model || x.llm_backend}</small>
            </button>
          ))}
        </section>
        <section className="panel">
          <div className="row cap">
            <h3>{p.name}</h3>
            <div className="row">
              <button
                disabled={!pid || busy}
                onClick={() =>
                  act(async () => {
                    const r = await send<Profile>(base, { clone_from: pid, name: p.name + ' 副本' });
                    await update(r.profile_id);
                  })
                }
              >
                <Copy size={14} /> 克隆
              </button>
              <button
                disabled={!pid || busy || pid === hub.active_profile_id}
                onClick={() =>
                  act(async () => {
                    await send('providers/active', { profile_id: pid });
                    await update(pid);
                  })
                }
              >
                <Check size={14} /> 设为默认
              </button>
              <button
                disabled={!pid || busy}
                onClick={() => {
                  if (confirm('确定删除此配置及保存的密钥？'))
                    void act(async () => {
                      await send(base + '/' + pid, {}, 'DELETE');
                      await update();
                    });
                }}
              >
                <Trash2 size={14} /> 删除
              </button>
            </div>
          </div>
          <div className="form pad">
            <div className="pair">
              {fields(['name'], ['配置名称'])}
              <label>
                调用方式
                <select
                  value={p.llm_backend}
                  onChange={(e) => {
                    change({ llm_backend: e.target.value });
                    setKey('');
                  }}
                >
                  {channels.map((b) => (
                    <option key={b} value={b}>
                      {b === 'api' ? 'API 调用' : b === 'scripted' ? '离线脚本' : '本地 CLI · ' + b}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            {api ? (
              <div className="pair">
                {fields(['base_url'], ['Base URL'])}
                <label>
                  API Key
                  <input
                    type="password"
                    autoComplete="new-password"
                    value={key}
                    placeholder={
                      p.has_api_key ? p.api_key_masked + ' · 留空保持已存密钥' : '仅保存在本机私有配置'
                    }
                    onChange={(e) => {
                      setKey(e.target.value);
                      wipe(false);
                    }}
                  />
                  {p.has_api_key && (
                    <span>
                      <input
                        type="checkbox"
                        checked={clear}
                        onChange={(e) => {
                          wipe(e.target.checked);
                          setKey('');
                        }}
                      />{' '}
                      清除已保存密钥
                    </span>
                  )}
                </label>
              </div>
            ) : (
              p.llm_backend !== 'scripted' && (
                <div className="pair">
                  {fields(
                    ['llm_cli_bin', 'llm_cli_extra_args'],
                    ['二进制路径（可选）', '额外参数（不含凭据）'],
                  )}
                  {p.llm_backend === 'custom-cli' && fields(['llm_cli_cmd'], ['自定义命令'])}
                </div>
              )
            )}
            {fields(['model'], ['模型名称'])}
            <div className="presets">
              {(api
                ? ['gpt-5.4', 'claude-sonnet-4-6', 'Qwen3.5-4B']
                : hub.backends.find((b) => b.backend === p.llm_backend)?.recommended_models || []
              ).map((x) => (
                <button key={x} onClick={() => change({ model: x })}>
                  {x}
                </button>
              ))}
            </div>
            <label>推理强度</label>
            <Effort value={p.reasoning_effort} change={(v) => change({ reasoning_effort: v })} />
            <div className="triple">
              {fields(
                ['llm_timeout_s', 'timeout_s', 'max_completion_tokens'],
                ['单次超时 (s)', '整集超时 (s)', '输出 Token 上限'],
              )}
            </div>
            <div className="row">
              {note && <span role="status">{note}</span>}
              <button
                className="secondary-button"
                disabled={busy || p.llm_backend === 'scripted'}
                onClick={() =>
                  act(async () => {
                    const result = await send<{
                      ok: boolean;
                      elapsed_s: number;
                      bbox_1000: number[];
                      advice: string;
                      error: string;
                    }>('providers/test', { profile_id: pid || undefined, overrides: payload });
                    show(
                      result.ok
                        ? '64×64 识别成功 · ' +
                            result.elapsed_s.toFixed(2) +
                            ' s · [' +
                            result.bbox_1000 +
                            ']'
                        : result.error + ' ' + result.advice,
                    );
                  })
                }
              >
                <Zap size={14} /> 多模态测活
              </button>
              <button
                className="primary-button"
                disabled={busy}
                onClick={() =>
                  act(async () => {
                    const r = await send<Profile>(
                      pid ? base + '/' + pid : base,
                      payload,
                      pid ? 'PUT' : 'POST',
                    );
                    await update(r.profile_id);
                    show('配置已保存');
                  })
                }
              >
                {busy ? '处理中…' : '保存配置'}
              </button>
            </div>
          </div>
        </section>
      </div>
    </main>
  );
}
