import { useMemo, useState } from 'react';
import { Search, RefreshCw, ChevronRight, Film, Clock3, Sparkles } from 'lucide-react';
import type { EpisodeListItem } from '../types/protocol';
import { duration, resultStatus } from '../utils/presentation';

interface Props {
  episodes: EpisodeListItem[];
  selectedUid: string | null;
  loading: boolean;
  onSelect: (uid: string) => void;
  onRescan: () => void;
}
import ExportPack from './ExportPack';
const filters = ['全部', '失败或假阳性', '含恢复', '成功'] as const;
export default function EpisodeSidebar({ episodes, selectedUid, loading, onSelect, onRescan }: Props) {
  const [batch, toggle] = useState(false),
    [ids, chooseIds] = useState<string[]>([]);
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<string>('全部');
  const [provider, choose] = useState(''),
    [mode, sense] = useState('');
  const tag = (item: EpisodeListItem) => [item.llm_backend, item.model].filter(Boolean).join(' · ');
  const visible = useMemo(
    () =>
      episodes.filter((item) => {
        const match = `${item.job_id} ${item.instruction} ${item.model} ${item.benchmark} ${item.llm_backend}`
          .toLowerCase()
          .includes(query.trim().toLowerCase());
        const status = resultStatus(item);
        return (
          (!provider || tag(item) === provider) &&
          (!mode || mode === item.perception_mode) &&
          match &&
          (filter === '全部' ||
            (filter === '失败或假阳性' && status !== 'SUCCESS') ||
            (filter === '含恢复' && item.recovery_triggers > 0) ||
            (filter === '成功' && status === 'SUCCESS'))
        );
      }),
    [episodes, query, filter, provider, mode],
  );
  return (
    <aside className="library" aria-label="任务库">
      <div className="library-top">
        <div>
          <span className="eyebrow">EPISODE LIBRARY</span>
          <h2>
            任务库 <span className="count">{episodes.length}</span>
          </h2>
        </div>
        <button className="batch-mode" aria-pressed={batch} onClick={() => toggle(!batch)}>
          {batch ? '退出多选' : '批量选择'}
        </button>
        <button
          className="icon-button"
          title="Rescan · 重新扫描磁盘"
          aria-label="Rescan"
          onClick={onRescan}
          disabled={loading}
        >
          <RefreshCw size={16} className={loading ? 'spin' : ''} />
        </button>
      </div>
      <label className="search">
        <Search size={15} />
        <input
          aria-label="搜索任务"
          placeholder="搜索任务、指令或模型…"
          value={query}
          onChange={(event) => setQuery(event.currentTarget.value)}
        />
      </label>
      <div className="row replay-filter">
        <select aria-label="筛选后端与模型" value={provider} onChange={(e) => choose(e.target.value)}>
          <option value="">全部后端与模型</option>
          {[...new Set(episodes.map(tag).filter(Boolean))].map((x) => (
            <option key={x}>{x}</option>
          ))}
        </select>
        <select aria-label="感知模式" value={mode} onChange={(e) => sense(e.target.value)}>
          <option value="">感知</option>
          <option value="gt">GT</option>
          <option value="obs">OBS</option>
        </select>
      </div>
      <div className="filters">
        {filters.map((item) => (
          <button
            key={item}
            className={filter === item ? 'filter active' : 'filter'}
            onClick={() => setFilter(item)}
          >
            {item}
          </button>
        ))}
      </div>
      {batch && (
        <div className="bulk">
          <button onClick={() => chooseIds(visible.map((s) => s.episode_uid))}>全选当前筛选结果</button>
          <button
            onClick={() =>
              chooseIds(
                visible.filter((s) => !s.objective_success || s.false_positive).map((s) => s.episode_uid),
              )
            }
          >
            选失败与假阳性
          </button>
          <button
            onClick={() =>
              chooseIds(visible.filter((s) => s.recovery_triggers > 0).map((s) => s.episode_uid))
            }
          >
            选含恢复任务
          </button>
          <button onClick={() => chooseIds([])}>清空</button>
        </div>
      )}
      <div className="library-meta">
        <span>{visible.length} 条任务记录</span>
        <span>磁盘回放</span>
      </div>
      <div className="episode-list">
        {visible.map((item) => (
          <button
            key={item.episode_uid}
            className={`episode-card ${selectedUid === item.episode_uid ? 'selected' : ''}`}
            onClick={() =>
              batch
                ? chooseIds(
                    ids.includes(item.episode_uid)
                      ? ids.filter((x) => x !== item.episode_uid)
                      : [...ids, item.episode_uid],
                  )
                : onSelect(item.episode_uid)
            }
            aria-pressed={batch ? ids.includes(item.episode_uid) : selectedUid === item.episode_uid}
          >
            <div className="card-head">
              {batch && (
                <input
                  type="checkbox"
                  aria-label={'选择 ' + item.episode_uid}
                  readOnly
                  checked={ids.includes(item.episode_uid)}
                />
              )}
              <span className={`badge ${resultStatus(item).toLowerCase()}`}>{resultStatus(item)}</span>
              <span className="card-arrow">
                <ChevronRight size={15} />
              </span>
            </div>
            <strong className="job-id" title={item.job_id}>
              {item.job_id}
            </strong>
            <p className="instruction">{item.instruction || '未记录任务指令'}</p>
            <span className="model-tag">
              {[item.llm_backend, item.model].filter(Boolean).join(' · ') || '未记录模型'}
              {item.reasoning_effort && ' @ ' + item.reasoning_effort} {item.perception_mode?.toUpperCase()}
            </span>
            <div className="card-stats">
              <span>
                <Clock3 size={12} />
                {duration(item.wall_clock_s)}
              </span>
              <span>
                <Sparkles size={12} />
                {item.llm_calls} LLM
              </span>
              <span>{(item.prompt_tokens + item.completion_tokens).toLocaleString()} tok</span>
            </div>
            <div className="card-bottom">
              <span>{item.benchmark || '未分类'}</span>
              <span>
                {item.has_video ? '视频' : '日志'}
                {item.recovery_triggers ? ` · ${item.recovery_triggers} 次恢复` : ''}
              </span>
            </div>
          </button>
        ))}
        {!visible.length && (
          <div className="empty small">
            <Film size={25} />
            <p>{loading ? '正在读取任务…' : episodes.length ? '没有符合条件的任务' : '还没有可回放的任务'}</p>
            <small>可调整筛选条件或重新扫描目录</small>
          </div>
        )}
      </div>
      {batch ? (
        <ExportPack ids={ids} title={'打包导出已选 ' + ids.length + ' 集给 Codex'} />
      ) : (
        <footer className="library-footer">
          <span className="status-dot" /> 独立回放 · 无需仿真环境
        </footer>
      )}
    </aside>
  );
}
