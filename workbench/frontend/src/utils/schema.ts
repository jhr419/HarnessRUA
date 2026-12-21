import { record } from './records.ts';
export type JsonSchema = Record<string, unknown>;
export function resolveSchema(schema: unknown, root: JsonSchema, depth = 0): JsonSchema {
  const value = record(schema);
  if (typeof value.$ref === 'string' && value.$ref.startsWith('#/') && depth < 12) {
    let resolved: unknown = root;
    for (const part of value.$ref.slice(2).split('/')) resolved = record(resolved)[part.replace(/~1/g, '/').replace(/~0/g, '~')];
    if (!resolved || resolved === schema) return value;
    return { ...resolveSchema(resolved, root, depth + 1), ...Object.fromEntries(Object.entries(value).filter(([key]) => key !== '$ref')) };
  }
  return value;
}
export function schemaDefault(schema: unknown, root: JsonSchema, depth = 0): unknown {
  if (depth > 12) return undefined;
  const value = resolveSchema(schema, root);
  if ('default' in value) return structuredClone(value.default);
  if ('const' in value) return value.const;
  if (Array.isArray(value.enum)) return value.enum[0];
  if (value.type === 'object' || value.properties) {
    const result: Record<string, unknown> = Object.create(null);
    for (const [key, field] of Object.entries(record(value.properties))) {
      const next = schemaDefault(field, root, depth + 1);
      if (next !== undefined) result[key] = next;
    }
    return result;
  }
  const branches = value.anyOf || value.oneOf;
  if (Array.isArray(branches)) return schemaDefault(branches.find(branch => record(branch).type !== 'null') ?? branches[0], root, depth + 1);
  // Do not invent arguments or camera/state identifiers for required fields.
  return undefined;
}
export function validateSchema(input: unknown, schema: unknown, root: JsonSchema, path = '$', depth = 0): string[] {
  if (schema === false) return [`${path}: 不允许该值`];
  if (depth > 20) return [`${path}: schema 嵌套过深`];
  const value = resolveSchema(schema, root), errors: string[] = [];
  const branches = value.anyOf || value.oneOf;
  if (Array.isArray(branches)) {
    const valid = branches.filter(branch => validateSchema(input, branch, root, path, depth + 1).length === 0).length;
    if (value.oneOf ? valid !== 1 : valid === 0) errors.push(`${path}: 不符合联合类型`);
  }
  if (Array.isArray(value.allOf)) for (const branch of value.allOf) errors.push(...validateSchema(input, branch, root, path, depth + 1));
  if (Array.isArray(value.enum) && !value.enum.some(item => JSON.stringify(item) === JSON.stringify(input))) errors.push(`${path}: 不在 enum 选项中`);
  if ('const' in value && JSON.stringify(input) !== JSON.stringify(value.const)) errors.push(`${path}: 不符合 const`);
  const kind = input === null ? 'null' : Array.isArray(input) ? 'array' : typeof input;
  const types = Array.isArray(value.type) ? value.type : typeof value.type === 'string' ? [value.type] : [];
  if (types.length && !types.some(type => type === kind || type === 'integer' && typeof input === 'number' && Number.isInteger(input))) return [...errors, `${path}: 需要 ${types.join(' / ')}`];
  if (typeof input === 'number') {
    if (!Number.isFinite(input)) errors.push(`${path}: 非有限数字`);
    for (const [key, test] of [['minimum', (n: number) => input >= n], ['maximum', (n: number) => input <= n], ['exclusiveMinimum', (n: number) => input > n], ['exclusiveMaximum', (n: number) => input < n]] as const)
      if (typeof value[key] === 'number' && !test(value[key] as number)) errors.push(`${path}: 违反 ${key}`);
  }
  if (typeof input === 'string') {
    if (typeof value.minLength === 'number' && [...input].length < value.minLength) errors.push(`${path}: 字符串过短`);
    if (typeof value.maxLength === 'number' && [...input].length > value.maxLength) errors.push(`${path}: 字符串过长`);
  }
  if (Array.isArray(input)) {
    if (typeof value.minItems === 'number' && input.length < value.minItems) errors.push(`${path}: 数组过短`);
    if (typeof value.maxItems === 'number' && input.length > value.maxItems) errors.push(`${path}: 数组过长`);
    input.forEach((item, index) => errors.push(...validateSchema(item, Array.isArray(value.prefixItems) && index < value.prefixItems.length ? value.prefixItems[index] : value.items, root, `${path}[${index}]`, depth + 1)));
  } else if (kind === 'object') {
    const object = record(input), properties = record(value.properties);
    if (Array.isArray(value.required)) for (const key of value.required) if (typeof key === 'string' && !Object.hasOwn(object, key)) errors.push(`${path}.${key}: 必填`);
    for (const [key, item] of Object.entries(object)) {
      if (Object.hasOwn(properties, key)) errors.push(...validateSchema(item, properties[key], root, `${path}.${key}`, depth + 1));
      else if (value.additionalProperties === false) errors.push(`${path}.${key}: 不允许额外字段`);
      else if (typeof value.additionalProperties === 'object') errors.push(...validateSchema(item, value.additionalProperties, root, `${path}.${key}`, depth + 1));
    }
  }
  return errors;
}
