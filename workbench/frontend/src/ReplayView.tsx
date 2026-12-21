import { useCallback, useEffect, useMemo, useState } from 'react';
import { Film, PanelLeftClose, PanelLeftOpen, AlertCircle, Database } from 'lucide-react';
import type { EpisodeBundleDetail, EpisodeListItem } from './types/protocol';
import EpisodeSidebar from './components/EpisodeSidebar';
import ExportPack from './components/ExportPack';
import ReplayVideoStage from './components/ReplayVideoStage';
import type { SeekRequest } from './components/ReplayVideoStage';
import DualTrackScrubber from './components/DualTrackScrubber';
import InspectorPanel from './components/InspectorPanel';
import { createTimeSyncIndex, getContextFromIndex } from './utils/timeSync';
import { duration, resultStatus } from './utils/presentation';
import { text } from './utils/records';

async function api<T>(path: string, options: RequestInit = {}): Promise<T> {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error(`请求失败 (${response.status})：${path}`);
  return response.json() as Promise<T>;
}
export default function ReplayView({ initial }: { initial: string | null }) {
  const [episodes, setEpisodes] = useState<EpisodeListItem[]>([]);
  const [uid, setUid] = useState<string | null>(initial);
  const [episode, setEpisode] = useState<EpisodeBundleDetail | null>(null);

  const [refreshing, setRefreshing] = useState(true);
  const [loading, setLoading] = useState(false);
  const [detailRevision, setDetailRevision] = useState(0);
  const [error, setError] = useState('');
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [frame, setFrame] = useState(0);
  const [mediaFrames, setMediaFrames] = useState(0);
  const [selectedEventIndex, setSelectedEventIndex] = useState<number | null>(null);
  const [seekRequest, setSeekRequest] = useState<SeekRequest>({ frame: 0, nonce: 0 });

  const loadLibrary = useCallback(async (rescan = false, signal?: AbortSignal) => {
    setRefreshing(true);
    setError('');
    try {
      const items = await api<EpisodeListItem[]>(rescan ? '/api/v2/episodes/rescan' : '/api/v2/episodes', {
        method: rescan ? 'POST' : 'GET',
        signal,
      });
      if (signal?.aborted) return;
      setEpisodes(items);
      if (rescan) setDetailRevision((previous) => previous + 1);
      setUid((current) =>
        items.some((item) => item.episode_uid === current) ? current : items[0]?.episode_uid || null,
      );
    } catch (reason) {
      if (!signal?.aborted) setError(reason instanceof Error ? reason.message : '无法连接回放服务');
    } finally {
      if (!signal?.aborted) setRefreshing(false);
    }
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    void loadLibrary(false, controller.signal);
    return () => controller.abort();
  }, [loadLibrary]);
  useEffect(() => {
    setEpisode(null);
    setMediaFrames(0);
    setFrame(0);
    setSelectedEventIndex(null);
    setSeekRequest((previous) => ({ frame: 0, nonce: previous.nonce + 1 }));
    if (!uid) {
      setLoading(false);
      return;
    }
    const controller = new AbortController();
    setLoading(true);
    setError('');
    const url = new URL(window.location.href);
    url.searchParams.set('episode', uid);
    window.history.replaceState(null, '', url);
    api<EpisodeBundleDetail>(`/api/v2/episodes/${encodeURIComponent(uid)}`, { signal: controller.signal })
      .then((detail) => {
        if (!controller.signal.aborted) {
          setEpisode(detail);
          setSelectedEventIndex(null);
        }
      })
      .catch((reason) => {
        if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : '任务加载失败');
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [uid, detailRevision]);

  const syncIndex = useMemo(() => createTimeSyncIndex(episode?.events || []), [episode]);
  const context = useMemo(
    () => getContextFromIndex(syncIndex, frame, selectedEventIndex),
    [syncIndex, frame, selectedEventIndex],
  );
  const totalFrames = episode
    ? episode.summary.video_frames ||
      (episode.frames.at(-1)?.frame_index ?? -1) + 1 ||
      mediaFrames ||
      Math.max(
        1,
        episode.events.reduce((maximum, event) => Math.max(maximum, event.video_frame_idx + 1), 0),
      )
    : 0;
  const frameStateId = episode?.frames.find((item) => item.frame_index === frame)?.state_id || '';
  const activeStateId =
    selectedEventIndex !== null
      ? text(context.latestStateEvent?.state_id) || frameStateId
      : frameStateId || text(context.latestStateEvent?.state_id);
  const handleFrame = useCallback(
    (next: number) => {
      setFrame(next);
      setSelectedEventIndex((previous) =>
        previous !== null && episode?.events[previous]?.video_frame_idx === next ? previous : null,
      );
    },
    [episode],
  );
  const handleSeek = useCallback(
    (target: number) => {
      const next = Math.max(0, Math.min(totalFrames - 1, Math.round(target)));
      setSelectedEventIndex(null);
      setFrame(next);
      setSeekRequest((previous) => ({ frame: next, nonce: previous.nonce + 1 }));
    },
    [totalFrames],
  );
  const selectEvent = useCallback(
    (index: number) => {
      if (!episode?.events[index]) return;
      const target = Math.max(0, Math.min(totalFrames - 1, episode.events[index].video_frame_idx));
      setSelectedEventIndex(index);
      setFrame(target);
      setSeekRequest((previous) => ({ frame: target, nonce: previous.nonce + 1 }));
    },
    [episode, totalFrames],
  );
  const setMediaCount = useCallback((count: number) => setMediaFrames(count), []);

  return (
    <div className={`workspace ${!sidebarOpen ? 'collapsed' : ''}`}>
      {sidebarOpen && (
        <EpisodeSidebar
          episodes={episodes}
          selectedUid={uid}
          loading={refreshing}
          onSelect={setUid}
          onRescan={() => {
            void loadLibrary(true);
          }}
        />
      )}
      <main className="main-content">
        <div className="page-heading">
          <div className="heading-line">
            <button
              className="icon-button sidebar-toggle"
              title={sidebarOpen ? '收起任务库' : '展开任务库'}
              aria-label={sidebarOpen ? '收起任务库' : '展开任务库'}
              onClick={() => setSidebarOpen(!sidebarOpen)}
            >
              {sidebarOpen ? <PanelLeftClose size={18} /> : <PanelLeftOpen size={18} />}
            </button>
            <span className="breadcrumb">
              WORKSPACE <span>/</span> REPLAY
            </span>
          </div>
          {episode ? (
            <ExportPack ids={[episode.summary.episode_uid]} />
          ) : (
            <span className="local-label">
              <Database size={12} />
              磁盘直读 · 帧级同步
            </span>
          )}
        </div>
        {error && (
          <div className="error-banner" role="alert">
            <AlertCircle size={17} />
            <span>{error}</span>
            <button
              onClick={() => {
                setDetailRevision((previous) => previous + 1);
                void loadLibrary(false);
              }}
            >
              重新连接
            </button>
          </div>
        )}
        {episode ? (
          <>
            <div className="episode-heading">
              <div>
                <div className="episode-kicker">
                  <span>{episode.summary.benchmark || 'EPISODE'}</span>
                  <span className={`badge ${resultStatus(episode.summary).toLowerCase()}`}>
                    {resultStatus(episode.summary)}
                  </span>
                </div>
                <h1>{episode.summary.instruction || episode.summary.job_id}</h1>
                <div className="episode-subtitle">
                  <code title={episode.summary.episode_uid}>{episode.summary.job_id}</code>
                  <span>·</span>
                  <span>
                    {[episode.summary.llm_backend, episode.summary.model].filter(Boolean).join(' · ') ||
                      '未记录模型'}
                  </span>
                </div>
              </div>
              <div className="episode-metrics">
                <div>
                  <strong>{duration(episode.summary.wall_clock_s)}</strong>
                  <span>WALL TIME</span>
                </div>
                <div>
                  <strong>
                    {episode.summary.llm_calls}
                    <small> calls</small>
                  </strong>
                  <span>LLM</span>
                </div>
                <div>
                  <strong>
                    {episode.summary.tool_calls}
                    <small> calls</small>
                  </strong>
                  <span>TOOLS</span>
                </div>
              </div>
            </div>
            <div className="replay-grid">
              <div className="replay-primary">
                <ReplayVideoStage
                  key={episode.summary.episode_uid}
                  episode={episode}
                  frame={frame}
                  totalFrames={totalFrames}
                  activeStateId={activeStateId}
                  context={context}
                  seekRequest={seekRequest}
                  onFrame={handleFrame}
                  onSeek={handleSeek}
                  onSelectEvent={selectEvent}
                  onMediaFrames={setMediaCount}
                />
                <DualTrackScrubber
                  episode={episode}
                  frame={frame}
                  totalFrames={totalFrames}
                  selectedEventIndex={selectedEventIndex}
                  onSeek={handleSeek}
                  onSelectEvent={selectEvent}
                />
              </div>
              <InspectorPanel
                episode={episode}
                onSeek={handleSeek}
                key={episode.summary.episode_uid}
                manifest={episode.manifest}
                events={episode.events}
                frame={frame}
                active={selectedEventIndex ?? context.latestEventIndex}
                stateId={activeStateId}
                snapshot={context.latestStateEvent?.snapshot}
                onSelect={selectEvent}
              />
            </div>
            <footer className="workspace-footer">
              <span title={episode.summary.episode_uid}>{episode.summary.episode_uid}</span>
              <span>Protocol v2 · {episode.summary.layout_kind}</span>
            </footer>
          </>
        ) : (
          <div className="empty workspace-empty">
            <Film size={42} />
            <h1>{loading || refreshing ? '正在载入回放…' : '从任务库开启一次回放'}</h1>
            <p>
              {error
                ? '请确认后端服务已启动，再重新连接。'
                : '视频、状态与每一次模型调用，在同一个时间轴上。'}
            </p>
            {!refreshing && !episodes.length && !error && (
              <small>当前目录没有任务，可运行示例模式或指定包含历史产物的目录。</small>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
