import { useEffect, useState } from 'react';
import { record, text } from '../../utils/records';
import { resolveSchema } from '../../utils/schema';
import type { JsonSchema } from '../../utils/schema';
interface Props { schema: unknown; root: JsonSchema; value: unknown; onChange: (value: unknown) => void; path?: string; required?: boolean; depth?: number; onValidity?: (path: string, valid: boolean) => void }
export default function SchemaFields({ schema, root, value, onChange, path = '$', required = true, depth = 0, onValidity }: Props) {
  const resolved = resolveSchema(schema, root), union = resolved.anyOf || resolved.oneOf;
  const alternatives = Array.isArray(union) ? union.filter(item => record(item).type !== 'null') : [];
  const spec = alternatives.length === 1 ? { ...resolveSchema(alternatives[0], root), ...Object.fromEntries(Object.entries(resolved).filter(([key]) => key !== 'anyOf' && key !== 'oneOf')) } : resolved;
  const id = `field-${path}`;
  const title = text(spec.title) || path.split('.').at(-1) || path;
  if (Array.isArray(spec.enum) || 'const' in spec) {
    const values = Array.isArray(spec.enum) ? spec.enum : [spec.const];
    return <label className="schema-field">{title}{required ? ' *' : ''}<select aria-label={path} value={value === undefined ? '' : JSON.stringify(value)} onChange={event => onChange(event.currentTarget.value === '' ? undefined : JSON.parse(event.currentTarget.value))}><option value="">请选择…</option>{values.map((item, index) => <option key={index} value={JSON.stringify(item)}>{typeof item === 'string' ? item : JSON.stringify(item)}</option>)}</select></label>;
  }
  if ((spec.type === 'object' || spec.properties) && depth < 8) {
    const object = record(value), properties = Object.entries(record(spec.properties));
    if (properties.length) return <fieldset className="schema-object"><legend>{title}</legend>{properties.map(([key, field]) => <SchemaFields key={key} schema={field} root={root} onValidity={onValidity} path={`${path}.${key}`} depth={depth + 1} required={Array.isArray(spec.required) && spec.required.includes(key)} value={object[key]} onChange={next => { const result = { ...object }; if (next === undefined) delete result[key]; else Object.defineProperty(result, key, { value: next, enumerable: true, writable: true, configurable: true }); onChange(result); }} />)}</fieldset>;
    if (spec.additionalProperties === false) return <p className="schema-empty">该工具没有参数</p>;
  }
  if (spec.type === 'boolean') return <label className="schema-field"><span>{title}{required ? ' *' : ''}</span><select aria-label={path} value={value === undefined ? '' : String(value)} onChange={event => onChange(event.currentTarget.value === '' ? undefined : event.currentTarget.value === 'true')}><option value="">未设置</option><option value="true">true</option><option value="false">false</option></select></label>;
  if (spec.type === 'string') return <label className="schema-field" htmlFor={id}>{title}{required ? ' *' : ''}<input id={id} aria-label={path} value={typeof value === 'string' ? value : ''} placeholder={text(spec.description)} onChange={event => onChange(event.currentTarget.value)} /></label>;
  if (spec.type === 'number' || spec.type === 'integer') return <label className="schema-field">{title}{required ? ' *' : ''}<input aria-label={path} type="number" step={spec.type === 'integer' ? 1 : 'any'} min={typeof spec.minimum === 'number' ? spec.minimum : undefined} max={typeof spec.maximum === 'number' ? spec.maximum : undefined} value={typeof value === 'number' ? value : ''} onChange={event => onChange(event.currentTarget.value === '' ? undefined : Number(event.currentTarget.value))} /></label>;
  return <JsonField path={path} title={title} required={required} value={value} description={text(spec.description) || (spec.type === 'array' ? '数组参数使用 JSON 输入' : '复杂参数使用 JSON 输入')} onChange={onChange} onValidity={onValidity} />;
}
function JsonField({ path, title, required, value, description, onChange, onValidity }: { path: string; title: string; required: boolean; value: unknown; description: string; onChange: (value: unknown) => void; onValidity?: (path: string, valid: boolean) => void }) {
  const [raw, setRaw] = useState(value === undefined ? '' : JSON.stringify(value));
  const [invalid, setInvalid] = useState(false);
  useEffect(() => { setRaw(value === undefined ? '' : JSON.stringify(value)); setInvalid(false); }, [value]);
  return <label className="schema-field">{title}{required ? ' *' : ''}<textarea aria-label={path} aria-invalid={invalid} value={raw} placeholder="JSON" onChange={event => {
    const next = event.currentTarget.value; setRaw(next);
    try { const parsed: unknown = next.trim() ? JSON.parse(next) : undefined; setInvalid(false); onValidity?.(path, true); onChange(parsed); }
    catch { setInvalid(true); onValidity?.(path, false); }
  }} /><small>{invalid ? '请输入有效 JSON；调用已禁用' : description}</small></label>;
}
