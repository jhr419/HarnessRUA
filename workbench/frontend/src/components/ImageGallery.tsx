import { useEffect, useRef, useState } from 'react';
export default function ImageGallery({ urls, onInspect }: { urls: string[]; onInspect?: () => void }) {
  const [zoom, setZoom] = useState<string | null>(null);
  const dialog = useRef<HTMLDialogElement | null>(null);
  useEffect(() => { if (zoom) dialog.current?.showModal(); else dialog.current?.close(); }, [zoom]);
  useEffect(() => { setZoom(null); }, [urls.join('\n')]);
  if (!urls.length) return <p className="inspector-empty">该调用未记录可访问的输入图片</p>;
  return <><div className="input-gallery">{urls.map((url, index) => <button key={`${url}-${index}`} title="放大模型输入图" onClick={() => { onInspect?.(); setZoom(url); }}><img loading="lazy" src={url} alt={`模型实际输入图 ${index + 1}`} /><span>INPUT {index + 1} · 放大</span></button>)}</div>
    <dialog ref={dialog} className="image-dialog" aria-label="模型输入图放大" onClose={() => setZoom(null)}><button autoFocus onClick={() => setZoom(null)} aria-label="关闭放大图">关闭 ×</button>{zoom && <img src={zoom} alt="模型实际输入图原图" />}</dialog></>;
}
