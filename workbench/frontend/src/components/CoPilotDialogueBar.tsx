import { useRef, useEffect } from 'react';
import { BrainCircuit, Settings2, Images } from 'lucide-react';
import type { dialogue, Mark } from '../utils/copilot';
import { numbers } from '../utils/records';
export default function CoPilotDialogueBar({
  info,
  marks,
  state,
  tool,
}: {
  info: ReturnType<typeof dialogue>;
  marks: Mark[];
  state: string;
  tool?: string;
}) {
  const log = useRef<HTMLDivElement | null>(null),
    gallery = useRef<HTMLDialogElement | null>(null);
  useEffect(() => {
    if (log.current) log.current.scrollTop = info.pending ? log.current.scrollHeight : 0;
  }, [info.thought, info.pending]);
  const m = marks.find((m) => m.kind.endsWith('_lock')) || marks.find((m) => m.selected);
  const fmt = (v: unknown, d: number) =>
    numbers(v, 3)
      ?.map((n) => n.toFixed(d))
      .join(' / ') || '—';
  return (
    <div className="copilot">
      <section>
        <header>
          <BrainCircuit size={15} />
          模型思考与判断
          <small className={info.pending ? 'pulse' : ''}>
            {info.pending ? '思考中 · ' : ''}
            {info.purpose}
          </small>
          {!!info.images.length && (
            <button onClick={() => gallery.current?.showModal()}>
              <Images size={13} />
              原图
            </button>
          )}
        </header>
        <div ref={log} className="thought">
          {info.thought || (info.pending ? '等待模型返回公开摘要…' : '暂无模型决策记录')}
        </div>
        <dialog ref={gallery} className="originals">
          <button onClick={() => gallery.current?.close()}>关闭原图 ×</button>
          {info.images.map((url, i) => (
            <img key={url} loading="lazy" src={url} alt={'输入 ' + (i + 1)} />
          ))}
        </dialog>
      </section>
      <section>
        <header>
          <Settings2 size={15} />
          Harness 执行<small>{state || info.state}</small>
        </header>
        <div className="thought">
          <b>{tool || info.action || '等待调度'}</b> {info.duration} {info.skill && ' · Skill ' + info.skill}
          {info.error && <div className="bad">{info.error}</div>}
          <div>WORLD XYZ　{fmt(m?.world_xyz, 3)}</div>
          <div>
            SIZE mm　{fmt(m?.size_mm, 1)}　
            {m?.in_workspace == null ? '' : m.in_workspace ? '范围内' : '超出工作区'}
          </div>
        </div>
      </section>
    </div>
  );
}
