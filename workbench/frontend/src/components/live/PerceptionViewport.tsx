import { useEffect, useRef, useState } from 'react';
import type { CameraFramePacket, WorkbenchManifest } from '../../types/protocol';
import { api } from '../../utils/api';
import { decodeDepthU16, depthToRgba, unprojectPixel } from '../../utils/depthColormap';
import { mapDetectionToVideo } from '../../utils/overlay';
interface Props { manifest: WorkbenchManifest; revision: number; connected: boolean }
export default function PerceptionViewport({ manifest, revision, connected }: Props) {
  const [cameraId, setCameraId] = useState(manifest.cameras[0]?.camera_id || '');
  const [packet, setPacket] = useState<CameraFramePacket | null>(null);
  const [depth, setDepth] = useState<Uint16Array | null>(null);
  const [error, setError] = useState('');
  const [near, setNear] = useState(.1), [far, setFar] = useState(2);
  const [point, setPoint] = useState<ReturnType<typeof unprojectPixel>>(null);
  const hoverPixel = useRef<{ u: number; v: number } | null>(null);
  const canvas = useRef<HTMLCanvasElement | null>(null), overlay = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    if (!manifest.cameras.some(camera => camera.camera_id === cameraId)) setCameraId(manifest.cameras[0]?.camera_id || '');
  }, [manifest, cameraId]);
  useEffect(() => { setPacket(null); setDepth(null); setPoint(null); setError(''); hoverPixel.current = null; }, [cameraId, connected]);
  useEffect(() => {
    if (!cameraId || !connected) return;
    const controller = new AbortController();
    let timer = 0;
    async function refresh() {
      try {
        const next = await api<CameraFramePacket>(`/api/v2/live/cameras/${encodeURIComponent(cameraId)}/frame`, { signal: controller.signal });
        let decoded: Uint16Array | null = null, depthError = '';
        try { decoded = next.depth_u16_zlib_b64 ? await decodeDepthU16(next.depth_u16_zlib_b64, next.width, next.height) : null; }
        catch (reason) { depthError = reason instanceof Error ? reason.message : '深度解码失败'; }
        if (!controller.signal.aborted) { setPacket(next); setDepth(decoded); setError(depthError); const pixel = hoverPixel.current; setPoint(decoded && pixel ? unprojectPixel(pixel.u, pixel.v, decoded, next) : null); }
      } catch (reason) { if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : '相机加载失败'); }
      finally { if (!controller.signal.aborted) timer = window.setTimeout(() => { void refresh(); }, 250); }
    }
    void refresh();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [cameraId, revision, connected]);
  useEffect(() => {
    if (!packet || !canvas.current || !depth) return;
    canvas.current.width = packet.width; canvas.current.height = packet.height;
    const drawing = canvas.current.getContext('2d');
    if (drawing && far > near) drawing.putImageData(new ImageData(depthToRgba(depth, near, far), packet.width, packet.height), 0, 0);
  }, [depth, packet, near, far]);
  useEffect(() => {
    if (!packet || !overlay.current) return;
    overlay.current.width = packet.width; overlay.current.height = packet.height;
    const drawing = overlay.current.getContext('2d');
    if (!drawing) return;
    for (const item of packet.overlays) {
      if (item.camera_id !== packet.camera_id) continue;
      const box = mapDetectionToVideo({ cameraId: item.camera_id, bbox: item.bbox_1000 || item.bbox, bboxSpace: item.bbox_1000 ? 'normalized_1000' : 'pixels', worldXYZ: item.world_xyz, sizeMm: item.size_mm, inWorkspace: item.in_workspace, label: item.label, stateId: '', toolName: '', eventIndex: 0 }, [packet.camera_id], packet.width, packet.height, 0, packet.width, packet.height);
      if (box) { drawing.strokeStyle = '#6bf2d6'; drawing.lineWidth = 2; drawing.strokeRect(box[0], box[1], box[2], box[3]); }
    }
  }, [packet]);
  function hover(event: import('react').PointerEvent<HTMLCanvasElement>) {
    if (!packet || !depth) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const pixel = { u: (event.clientX - rect.left) / rect.width * packet.width, v: (event.clientY - rect.top) / rect.height * packet.height };
    hoverPixel.current = pixel; setPoint(unprojectPixel(pixel.u, pixel.v, depth, packet));
  }
  const camera = manifest.cameras.find(item => item.camera_id === cameraId);
  const ratio = `${packet?.width || camera?.width || 1} / ${packet?.height || camera?.height || 1}`;
  function leave() { hoverPixel.current = null; setPoint(null); }
  const vector = (value: number[] | undefined) => value ? value.map(item => item.toFixed(4)).join(' / ') : '—';
  return <section className="perception-panel panel"><div className="section-heading"><div><span className="eyebrow">LIVE PERCEPTION</span><h3>实时感知与深度反投影</h3></div><select aria-label="实时相机" value={cameraId} onChange={event => setCameraId(event.currentTarget.value)}>{manifest.cameras.map(camera => <option key={camera.camera_id} value={camera.camera_id}>{camera.label || camera.camera_id}</option>)}</select></div>
    {!manifest.cameras.length && <p className="inspector-empty">manifest 未提供相机</p>}
    {error && <p role="alert" className="failure-message">{error}</p>}
    <div className="perception-grid"><figure><figcaption>RGB · {packet ? `${packet.width} × ${packet.height}` : '等待画面'}</figcaption><div className="sensor-frame" style={{ aspectRatio: ratio }}>{packet && <img src={`data:image/jpeg;base64,${packet.rgb_jpeg_b64}`} alt="实时 RGB 相机画面" />}<canvas ref={overlay} aria-label="实时 RGB 检测叠加" onPointerMove={hover} onPointerLeave={leave} /></div></figure>
      <figure><figcaption>DEPTH · uint16 mm · Turbo 256</figcaption><div className="sensor-frame" style={{ aspectRatio: ratio }}><canvas ref={canvas} aria-label="16-bit 深度悬停反投影画布" onPointerMove={hover} onPointerLeave={leave} />{!depth && <span className="depth-empty">{packet ? '该相机未提供深度' : '等待深度数据'}</span>}</div></figure></div>
    <div className="depth-scale"><label>近端 (m)<input aria-label="深度近端米" type="number" min={0} step={.1} value={near} onChange={event => { const next = Number(event.currentTarget.value); if (Number.isFinite(next) && next >= 0 && next < far) setNear(next); }} /></label><span className="turbo-gradient" /><label>远端 (m)<input aria-label="深度远端米" type="number" min={.001} step={.1} value={far} onChange={event => { const next = Number(event.currentTarget.value); if (Number.isFinite(next) && next > near) setFar(next); }} /></label></div>
    <div className="depth-readout" aria-live="polite"><div><span>PIXEL / DEPTH</span><code>{point ? `(${point.u}, ${point.v}) · ${point.depthM.toFixed(3)} m` : '悬停画布以读取米制深度'}</code></div><div><span>CAMERA XYZ (m)</span><code>{vector(point?.cameraXYZ)}</code></div><div><span>WORLD XYZ (m)</span><code>{vector(point?.worldXYZ)}</code></div></div>
  </section>;
}
