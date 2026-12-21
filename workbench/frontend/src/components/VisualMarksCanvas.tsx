import { useRef, useEffect } from 'react';
import type { Mark, Layout } from '../utils/copilot';
import { drawMarks } from '../utils/overlay';
export function MarkFilters({ mask, set }: { mask: number; set: (v: number) => void }) {
  return (
    <div className="mark-filters">
      {['模型关注', '目标与落点', '规划轨迹'].map((name, i) => (
        <button key={name} aria-pressed={!!(mask & (1 << i))} onClick={() => set(mask ^ (1 << i))}>
          <i />
          {name}
        </button>
      ))}
    </div>
  );
}
export default function VisualMarksCanvas({
  layout,
  marks,
  mask,
}: {
  layout: Layout;
  marks: Mark[];
  mask: number;
}) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext('2d');
    if (ctx) drawMarks(ctx, layout, marks, mask);
  }, [layout, marks, mask]);
  return (
    <canvas
      aria-label="感知检测框叠加层"
      ref={ref}
      width={layout.camera_width * layout.camera_ids.length}
      height={layout.header_height + layout.camera_height}
    />
  );
}
