import type { CameraFramePacket } from '../types/protocol.ts';
import { TURBO_LUT } from './turboLut.ts';

export async function decodeDepthU16(encoded: string, width: number, height: number): Promise<Uint16Array> {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0 || width * height > 16_777_216)
    throw new Error('深度尺寸无效');
  if (typeof DecompressionStream === 'undefined') throw new Error('当前浏览器不支持原生深度解压，请使用较新版本浏览器');
  const bytes = Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'));
  const reader = stream.getReader(), expected = width * height * 2;
  const raw = new Uint8Array(expected);
  let offset = 0;
  try {
    while (true) {
      const chunk = await reader.read();
      if (chunk.done) break;
      if (offset + chunk.value.length > expected) throw new Error('深度解压结果超出尺寸限制');
      raw.set(chunk.value, offset); offset += chunk.value.length;
    }
    if (offset !== expected) throw new Error('深度数据长度与相机尺寸不符');
  } catch (error) { await reader.cancel().catch(() => undefined); throw error; }
  finally { reader.releaseLock(); }
  const view = new DataView(raw.buffer), depth = new Uint16Array(width * height);
  for (let index = 0; index < depth.length; index++) depth[index] = view.getUint16(index * 2, true);
  return depth;
}
export function depthToRgba(depth: Uint16Array, nearM: number, farM: number): Uint8ClampedArray<ArrayBuffer> {
  if (!Number.isFinite(nearM) || !Number.isFinite(farM) || nearM < 0 || farM <= nearM) throw new Error('深度色阶范围无效');
  const pixels = new Uint8ClampedArray(depth.length * 4);
  for (let index = 0; index < depth.length; index++) {
    const color = Math.round(Math.max(0, Math.min(1, (depth[index] / 1000 - nearM) / (farM - nearM))) * 255);
    if (depth[index] > 0) { pixels[index * 4] = TURBO_LUT[color * 3]; pixels[index * 4 + 1] = TURBO_LUT[color * 3 + 1]; pixels[index * 4 + 2] = TURBO_LUT[color * 3 + 2]; }
    pixels[index * 4 + 3] = 255;
  }
  return pixels;
}
export function unprojectPixel(u: number, v: number, depth: Uint16Array, packet: Pick<CameraFramePacket, 'width' | 'height' | 'K' | 'cam_to_world'>) {
  if (!Number.isFinite(u) || !Number.isFinite(v) || u < 0 || v < 0 || u >= packet.width || v >= packet.height || depth.length !== packet.width * packet.height) return null;
  const x = Math.floor(u), y = Math.floor(v), z = depth[y * packet.width + x] / 1000;
  const { K, cam_to_world: transform } = packet;
  if (!z || K.length !== 3 || K.some(row => row.length !== 3 || row.some(value => !Number.isFinite(value))) || transform.length !== 4 || transform.some(row => row.length !== 4 || row.some(value => !Number.isFinite(value)))) return null;
  // Invert the full pinhole 3x3, including skew; do not assume K is diagonal.
  const [a, b, c] = K[0], [d, e, f] = K[1], [g, h, i] = K[2];
  const determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (Math.abs(determinant) < 1e-12) return null;
  const ray = [((e*i-f*h)*x+(c*h-b*i)*y+b*f-c*e)/determinant,
    ((f*g-d*i)*x+(a*i-c*g)*y+c*d-a*f)/determinant,
    ((d*h-e*g)*x+(b*g-a*h)*y+a*e-b*d)/determinant];
  if (Math.abs(ray[2]) < 1e-12) return null;
  const camera = [ray[0] / ray[2] * z, ray[1] / ray[2] * z, z];
  const point = [...camera, 1];
  const worldH = transform.map(row => row.reduce((sum, value, index) => sum + value * point[index], 0));
  if (Math.abs(worldH[3]) < 1e-12) return null;
  return { u: x, v: y, depthM: z, cameraXYZ: camera, worldXYZ: worldH.slice(0, 3).map(value => value / worldH[3]) };
}
