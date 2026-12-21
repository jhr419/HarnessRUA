import { parseJsonText } from '../utils/inspector';
export default function JsonBlock({ value, label }: { value: unknown; label?: string }) {
  const parsed = parseJsonText(value);
  const source = typeof parsed === 'string' ? parsed : JSON.stringify(parsed ?? null, null, 2);
  const parts: Array<string | import('react').JSX.Element> = [];
  const pattern = /"(?:\\.|[^"\\])*"(?=\s*:)|"(?:\\.|[^"\\])*"|\b(?:true|false|null)\b|-?\b\d+(?:\.\d+)?(?:e[+-]?\d+)?/gi;
  let offset = 0;
  for (const match of source.matchAll(pattern)) {
    parts.push(source.slice(offset, match.index));
    const token = match[0];
    const kind = token.startsWith('"') ? /^\s*:/.test(source.slice(match.index + token.length)) ? 'key' : 'string' : /^[tfn]/i.test(token) ? 'literal' : 'number';
    parts.push(<span key={match.index} className={`json-${kind}`}>{token}</span>);
    offset = match.index + token.length;
  }
  parts.push(source.slice(offset));
  return <pre className="json-block" aria-label={label} tabIndex={0}>{parts}</pre>;
}
