import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Play,
  Pause,
  SkipBack,
  SkipForward,
  ChevronLeft,
  ChevronRight,
  Sparkles,
  VideoOff,
} from 'lucide-react';
import type { EpisodeBundleDetail } from '../types/protocol';
import type { FrameContext } from '../utils/timeSync';
import { findActiveFrameIndex } from '../utils/timeSync';
import { assetUrl, stringList, record } from '../utils/records';
import { dialogue, replayMarks, playbackSpeed } from '../utils/copilot';
import VisualMarksCanvas, { MarkFilters } from './VisualMarksCanvas';
import CoPilotDialogueBar from './CoPilotDialogueBar';

export interface SeekRequest {
  frame: number;
  nonce: number;
}
interface Props {
  episode: EpisodeBundleDetail;
  frame: number;
  totalFrames: number;
  activeStateId: string;
  context: FrameContext;
  seekRequest: SeekRequest;
  onFrame: (frame: number) => void;
  onSeek: (frame: number) => void;
  onSelectEvent: (index: number) => void;
  onMediaFrames: (frames: number) => void;
}
export default function ReplayVideoStage({
  episode,
  frame,
  totalFrames,
  activeStateId,
  context,
  seekRequest,
  onFrame,
  onSeek,
  onSelectEvent,
  onMediaFrames,
}: Props) {
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const pendingSeek = useRef(seekRequest);
  const [playing, setPlaying] = useState(false);
  const [mask, filter] = useState(7),
    [fast, toggle] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [mediaError, setMediaError] = useState('');
  const [nativeSize, setNativeSize] = useState<[number, number]>([
    episode.camera_width * Math.max(1, episode.video_cameras.length),
    episode.camera_height + episode.header_height,
  ]);
  const fps = episode.summary.video_fps;
  const frameMap = useMemo(
    () => new Map(episode.frames.map((item) => [item.frame_index, item])),
    [episode.frames],
  );
  const currentMeta = frameMap.get(frame);
  const activeEvent = context.latestEventIndex === null ? null : episode.events[context.latestEventIndex];
  const simTime = currentMeta?.simulation_time ?? activeEvent?.sim_time_s;
  const wallTime = currentMeta?.wall_clock_elapsed_s ?? activeEvent?.wall_clock_s;
  const state = episode.manifest.states.find((item) => item.state_id === activeStateId);
  const layout = {
    camera_ids: episode.video_cameras,
    camera_width: episode.camera_width,
    camera_height: episode.camera_height,
    header_height: episode.header_height,
  };
  const info = useMemo(
    () => dialogue(episode.events, context.latestEventIndex ?? -1, episode.video_cameras[0]),
    [episode, context.latestEventIndex],
  );
  const marks = replayMarks(
    info.marks,
    currentMeta?.visual_marks,
    context.detections,
    activeStateId,
    layout,
    info.released,
  );
  const rate = playbackSpeed(speed, fast, currentMeta?.phase);
  const keyframes = useMemo(
    () =>
      stringList(episode.manifest.keyframes)
        .map((path) => {
          const match = path.match(/(\d+)\.[^.]+$/);
          return {
            path,
            frame: Number(record(episode.manifest.checkpoint_frames)[path] ?? (match ? Number(match[1]) : 0)),
          };
        })
        .sort((a, b) => a.frame - b.frame),
    [episode.manifest],
  );
  const still = [...keyframes].reverse().find((item) => item.frame <= frame) || keyframes[0];
  const hasVideo = !!episode.video_url && !mediaError;

  function publishVideoFrame(time?: number) {
    const video = videoRef.current;
    if (video)
      onFrame(
        findActiveFrameIndex(time ?? video.currentTime, fps, totalFrames || Math.ceil(video.duration * fps)),
      );
  }
  function applySeek() {
    const video = videoRef.current;
    if (video && video.readyState >= 1 && Number.isFinite(video.duration)) {
      video.currentTime = Math.max(
        0,
        Math.min((pendingSeek.current.frame + 0.25) / fps, Math.max(0, video.duration - 0.001)),
      );
    }
  }
  useEffect(() => {
    pendingSeek.current = seekRequest;
    videoRef.current?.pause();
    applySeek();
  }, [seekRequest]);
  useEffect(() => {
    const video = videoRef.current;
    if (!video || !hasVideo) return;
    let cancelled = false,
      callback = 0,
      animation = 0;
    const nativeCallbacks = typeof video.requestVideoFrameCallback === 'function';
    function nativeFrame(_now: number, metadata: VideoFrameCallbackMetadata) {
      if (cancelled) return;
      onFrame(findActiveFrameIndex(metadata.mediaTime, fps, totalFrames || Math.ceil(video!.duration * fps)));
      callback = video!.requestVideoFrameCallback(nativeFrame);
    }
    function fallback() {
      if (cancelled) return;
      if (!video!.paused)
        onFrame(
          findActiveFrameIndex(video!.currentTime, fps, totalFrames || Math.ceil(video!.duration * fps)),
        );
      animation = requestAnimationFrame(fallback);
    }
    if (nativeCallbacks) callback = video.requestVideoFrameCallback(nativeFrame);
    else animation = requestAnimationFrame(fallback);
    return () => {
      cancelled = true;
      if (nativeCallbacks) video.cancelVideoFrameCallback(callback);
      cancelAnimationFrame(animation);
    };
  }, [episode.summary.episode_uid, hasVideo, fps, totalFrames, onFrame]);
  useEffect(() => {
    if (videoRef.current) videoRef.current.playbackRate = rate;
  }, [rate, hasVideo]);
  async function togglePlayback() {
    const video = videoRef.current;
    if (!video) return;
    if (!video.paused) video.pause();
    else {
      try {
        await video.play();
      } catch {
        setMediaError('浏览器未能播放该视频，可尝试重新选择任务或使用支持 H.264 的浏览器。');
      }
    }
  }
  return (
    <section className="video-panel panel" aria-label="同步回放播放器">
      <div className="stage-heading">
        <div className="stage-title">
          <span className="live-square" />
          <span>同步回放画面</span>
        </div>
        <MarkFilters mask={mask} set={filter} />
      </div>
      <div className="camera-strip">
        {episode.video_cameras.map((camera, index) => (
          <span key={camera}>
            <i />
            {episode.manifest.cameras.find((item) => item.camera_id === camera)?.label || camera}
            <small>CAM {String(index + 1).padStart(2, '0')}</small>
          </span>
        ))}
      </div>
      <div className="stage-mat">
        <div className="video-viewport" style={{ aspectRatio: `${nativeSize[0]} / ${nativeSize[1]}` }}>
          {hasVideo ? (
            <video
              ref={videoRef}
              src={episode.video_url || undefined}
              preload="metadata"
              playsInline
              muted
              onLoadedMetadata={(event) => {
                const video = event.currentTarget;
                setNativeSize([video.videoWidth || nativeSize[0], video.videoHeight || nativeSize[1]]);
                if (Number.isFinite(video.duration)) onMediaFrames(Math.ceil(video.duration * fps));
                video.playbackRate = rate;
                applySeek();
              }}
              onTimeUpdate={() => publishVideoFrame()}
              onSeeked={() => publishVideoFrame()}
              onPlay={() => setPlaying(true)}
              onPause={() => setPlaying(false)}
              onEnded={() => setPlaying(false)}
              onError={() => {
                setPlaying(false);
                setMediaError('视频资源加载失败，日志与关键帧仍可浏览。');
              }}
            />
          ) : still ? (
            <img
              src={assetUrl(episode.summary.episode_uid, still.path)}
              alt={`Frame ${still.frame} 关键帧`}
              onLoad={(event) =>
                setNativeSize([event.currentTarget.naturalWidth, event.currentTarget.naturalHeight])
              }
            />
          ) : (
            <div className="no-video">
              <VideoOff size={36} />
              <strong>该任务没有可播放的视频</strong>
              <span>仍可通过下方时间轴检查事件记录</span>
            </div>
          )}
          <VisualMarksCanvas layout={layout} marks={marks} mask={mask} />
        </div>
        <div className="video-caption">
          <span className="record-indicator" />
          {hasVideo ? 'RECORDED EPISODE' : still ? 'KEYFRAME FALLBACK' : 'EVENT LOG'}
          <span className="stage-state">{state?.label || activeStateId || '—'}</span>
        </div>
      </div>
      {mediaError && (
        <p className="media-warning" role="status">
          {mediaError}
        </p>
      )}
      {!episode.frames.length && <p className="media-warning">缺少逐帧索引，物理时间来自最近事件。</p>}
      <CoPilotDialogueBar info={info} marks={marks} state={activeStateId} tool={currentMeta?.active_tool} />
      <div className="transport">
        <div className="transport-buttons">
          <button
            title="上一事件"
            aria-label="上一事件"
            disabled={context.previousEventIndex === null}
            onClick={() => context.previousEventIndex !== null && onSelectEvent(context.previousEventIndex)}
          >
            <SkipBack size={16} />
          </button>
          <button title="上一帧" aria-label="上一帧" disabled={frame <= 0} onClick={() => onSeek(frame - 1)}>
            <ChevronLeft size={17} />
            <small>1</small>
          </button>
          <button
            className="play-button"
            title={playing ? '暂停' : '播放'}
            aria-label={playing ? '暂停' : '播放'}
            disabled={!hasVideo}
            onClick={() => {
              void togglePlayback();
            }}
          >
            {playing ? <Pause size={17} /> : <Play size={17} />}
          </button>
          <button
            title="下一帧"
            aria-label="下一帧"
            disabled={frame >= totalFrames - 1}
            onClick={() => onSeek(frame + 1)}
          >
            <small>1</small>
            <ChevronRight size={17} />
          </button>
          <button
            title="下一事件"
            aria-label="下一事件"
            disabled={context.nextEventIndex === null}
            onClick={() => context.nextEventIndex !== null && onSelectEvent(context.nextEventIndex)}
          >
            <SkipForward size={16} />
          </button>
          <span className="transport-divider" />
          <button
            className="next-llm"
            disabled={context.nextLlmEventIndex === null}
            onClick={() => context.nextLlmEventIndex !== null && onSelectEvent(context.nextLlmEventIndex)}
          >
            <Sparkles size={14} />
            下一 LLM
          </button>
        </div>
        <button className="fast" aria-pressed={fast} onClick={() => toggle(!fast)}>
          ⚡ 思考段 4× 快进
        </button>
        <select
          aria-label="播放倍速"
          value={speed}
          onChange={(event) => setSpeed(Number(event.currentTarget.value))}
        >
          {[0.25, 0.5, 1, 2].map((rate) => (
            <option key={rate} value={rate}>
              {rate}×
            </option>
          ))}
        </select>
      </div>
      <div className="clock-strip">
        <span>
          Frame <b>{String(frame).padStart(3, '0')}</b> / {Math.max(0, totalFrames - 1)}
        </span>
        <span>
          Sim <b>{simTime?.toFixed(2) ?? '—'}s</b>
        </span>
        <span>
          Wall <b>{wallTime?.toFixed(2) ?? '—'}s</b>
        </span>
        <small>
          {fps} FPS · {episode.frames.length ? '逐帧索引' : '事件索引'}
        </small>
      </div>
    </section>
  );
}
