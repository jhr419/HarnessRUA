import type { CameraSpec } from '../types/protocol.ts';
import type { DetectionResult } from './timeSync.ts';

/** Coordinates are in the native composited video, including its top header. */
export function mapDetectionToVideo(
  detection: DetectionResult,
  cameras: string[],
  cameraWidth: number,
  cameraHeight: number,
  headerHeight: number,
  videoWidth: number,
  videoHeight: number,
  specs: CameraSpec[] = [],
): number[] | null {
  if (
    !detection.bbox ||
    detection.bbox.length !== 4 ||
    !detection.bbox.every(Number.isFinite) ||
    !Number.isFinite(headerHeight) ||
    headerHeight < 0 ||
    !cameras.length ||
    [cameraWidth, cameraHeight, videoWidth, videoHeight].some((x) => !Number.isFinite(x) || x <= 0)
  )
    return null;
  const cameraIndex = detection.cameraId
    ? cameras.indexOf(detection.cameraId)
    : cameras.length === 1
      ? 0
      : -1;
  if (cameraIndex < 0) return null;
  const spec = specs.find((x) => x.camera_id === cameras[cameraIndex]);
  const sourceWidth = detection.bboxSpace === 'normalized_1000' ? 1000 : spec?.width || cameraWidth;
  const sourceHeight = detection.bboxSpace === 'normalized_1000' ? 1000 : spec?.height || cameraHeight;
  if (![sourceWidth, sourceHeight].every((value) => Number.isFinite(value) && value > 0)) return null;
  const [x1, y1, x2, y2] = detection.bbox;
  const left = (Math.max(0, Math.min(sourceWidth, Math.min(x1, x2))) / sourceWidth) * cameraWidth;
  const right = (Math.max(0, Math.min(sourceWidth, Math.max(x1, x2))) / sourceWidth) * cameraWidth;
  const top = (Math.max(0, Math.min(sourceHeight, Math.min(y1, y2))) / sourceHeight) * cameraHeight;
  const bottom = (Math.max(0, Math.min(sourceHeight, Math.max(y1, y2))) / sourceHeight) * cameraHeight;
  if (right <= left || bottom <= top) return null;
  const sx = videoWidth / (cameraWidth * cameras.length),
    sy = videoHeight / (cameraHeight + headerHeight);
  return [
    (cameraIndex * cameraWidth + left) * sx,
    (headerHeight + top) * sy,
    (right - left) * sx,
    (bottom - top) * sy,
  ];
}

import type { Mark, Layout } from './copilot.ts';
export function drawMarks(c: CanvasRenderingContext2D, layout: Layout, marks: Mark[], mask: number) {
  c.clearRect(0, 0, c.canvas.width, c.canvas.height);
  const { camera_width: w, camera_height: h, header_height: y } = layout;
  const valid = (p: unknown, n = 2): p is number[] =>
    Array.isArray(p) && p.length === n && p.every(Number.isFinite);
  const px = (n: number) => (Math.max(0, Math.min(1000, n)) * w) / 1000;
  const py = (n: number) => (Math.max(0, Math.min(1000, n)) * h) / 1000;
  for (const m of marks) {
    const col = layout.camera_ids.indexOf(m.camera_id);
    const group = m.kind === 'planned_path' ? 4 : m.kind.endsWith('_lock') ? 2 : 1;
    if (col < 0 || !(mask & group)) continue;
    c.save();
    c.translate(col * w, y);
    c.beginPath();
    c.rect(0, 0, w, h);
    c.clip();
    const color = group === 4 ? '#ffcd63' : group === 1 ? '#d5a3ff' : '#50f4cc';
    c.strokeStyle = c.fillStyle = color;
    c.lineWidth = Math.max(1.6, w / 210);
    c.shadowColor = '#0c1222';
    c.shadowBlur = 3;
    if (m.kind === 'candidate' && !m.selected) {
      c.globalAlpha = 0.68;
      c.setLineDash([6, 4]);
    }
    const b = m.bbox_1000;
    if (valid(b, 4)) {
      const x = px(b[0]),
        t = py(b[1]);
      c.strokeRect(x, t, px(b[2]) - x, py(b[3]) - t);
      const label = (m.selected ? '✓ 选中 · ' : '') + (m.label || m.kind);
      c.font = '600 ' + Math.max(11, w / 37) + 'px system-ui';
      const width = Math.min(w, c.measureText(label).width + 12),
        left = Math.min(x, w - width),
        top = t >= 22 ? t - 22 : t;
      c.fillRect(left, top, width, 21);
      c.fillStyle = '#101d2a';
      c.shadowBlur = 0;
      c.fillText(label, left + 6, top + 15, width - 10);
    }
    if (Array.isArray(m.polyline_1000)) {
      c.setLineDash([7, 4]);
      c.beginPath();
      for (const p of m.polyline_1000) if (valid(p)) c.lineTo(px(p[0]), py(p[1]));
      c.stroke();
    }
    if (valid(m.point_1000)) {
      const [u, v] = m.point_1000,
        x = px(u),
        t = py(v);
      c.setLineDash([]);
      c.beginPath();
      c.moveTo(x - 9, t);
      c.lineTo(x + 9, t);
      c.moveTo(x, t - 9);
      c.lineTo(x, t + 9);
      c.stroke();
    }
    c.restore();
  }
}
