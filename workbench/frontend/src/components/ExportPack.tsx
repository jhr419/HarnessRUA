import { useState } from 'react';
import { PackageOpen } from 'lucide-react';
export default function ExportPack({
  ids,
  title,
  compact = false,
}: {
  ids: string[];
  title?: string;
  compact?: boolean;
}) {
  const [video, include] = useState(true),
    [busy, wait] = useState(false),
    [error, fail] = useState('');
  async function download() {
    wait(true);
    fail('');
    try {
      const res = await fetch('/api/v2/episodes/export-pack', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ episode_uids: ids, include_video: video }),
      });
      if (!res.ok) throw Error();
      const a = document.createElement('a');
      a.download =
        res.headers.get('content-disposition')?.match(/filename="([^"]+)"/)?.[1] || 'rua_codex_diag.zip';
      a.href = URL.createObjectURL(await res.blob());
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 30000);
    } catch {
      fail('导出失败，请检查单集是否已归档。');
    } finally {
      wait(false);
    }
  }
  return (
    <div className="pack">
      {!compact && (
        <label>
          <input type="checkbox" checked={video} onChange={(e) => include(e.target.checked)} />
          包含视频
        </label>
      )}
      <button disabled={!ids.length || busy} onClick={download}>
        <PackageOpen size={14} />
        {busy ? '正在打包…' : title || '导出诊断包 (.zip)'}
      </button>
      {error && (
        <small role="alert" className="bad">
          {error}
        </small>
      )}
    </div>
  );
}
