/** A film out of the live picture: tools/gpu.sh node engine/tools/film.mjs --scene ship/columbus7 --out film.mp4 [--size 1920x1080] [--fps 30] [--sub 2]
 *  Each cut goes evenly (softly at both ends) from one view to the next; sub: frames drawn for each one kept. */
import { createRequire } from 'node:module'; import { spawn } from 'node:child_process'; import { join } from 'node:path';
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i < 0 ? d : process.argv[i + 1]; }; if (!process.env.GPU_JOB) { console.error('use tools/gpu.sh'); process.exit(2); }
const { chromium } = createRequire(join(import.meta.dirname, '../../package.json'))('playwright-core'), [w, h] = arg('size', '1920x1080').split('x'), fps = Number(arg('fps', 30)), sub = Number(arg('sub', 2)), only = arg('only', '');
const CUTS = [
  { name: 'table', s: 7, a: { x: 827.4, z: 2149.2, h: 1.45, yaw: 303, pitch: -3, fov: 42, hour: 13.2, wet: 0 }, b: { x: 826.5, z: 2150.2, h: 1.38, yaw: 297, pitch: -2 } },
  { name: 'her', s: 7, a: { x: 863.4, z: 2191.6, h: 1.6, yaw: 338, pitch: 0, fov: 30, hour: 16, wet: 0 }, b: { x: 864.6, z: 2192.4, h: 1.6, yaw: 330, pitch: 0 } },
  { name: 'crossing', s: 9, a: { x: 797.4, z: 2192.8, h: 1.7, yaw: 137, pitch: 3, fov: 47, hour: 17, cloud: 0.5, wet: 0 }, b: { x: 799.2, z: 2191, h: 1.7, yaw: 131, pitch: 3 } },
  { name: 'cafe', s: 8, a: { x: 819.6, z: 2159.4, h: 1.65, yaw: 137, pitch: 1, fov: 46, hour: 18.7, wet: 0 }, b: { x: 826.4, z: 2152.2, h: 1.6, yaw: 137, pitch: 1 } },
  { name: 'broadway', s: 8, a: { x: 806, z: 2170, h: 1.7, yaw: 56, pitch: 3, fov: 55, hour: 19.35, wet: 0.2 }, b: { x: 806.8, z: 2171.2, h: 1.7, yaw: 64, pitch: 3 } },
  { name: 'night', s: 10, a: { x: 789.5, z: 2177.5, h: 1.6, yaw: 80, pitch: 1, fov: 52, hour: 21.3, wet: 0.45 }, b: { x: 791.5, z: 2178.3, h: 1.6, yaw: 70, pitch: 1 } },
  { name: 'taqueria', s: 9, a: { x: 821.6, z: 2157.4, h: 1.6, yaw: 135, pitch: 1, fov: 48, hour: 21, wet: 0.35 }, b: { x: 825.2, z: 2153.6, h: 1.55, yaw: 139, pitch: 0 } },
].filter((c) => !only || only.split(',').includes(c.name));
const b = await chromium.launch({ channel: 'chromium', headless: true, args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--use-webgpu-adapter=default', '--ignore-gpu-blocklist', '--disable-gpu-sandbox'] }), p = await b.newPage();
p.on('console', (m) => /Context Provider|\[vite\]|404|external/.test(m.text()) || console.log('  ', m.text().slice(0, 600))); await p.goto(`${arg('url', 'http://127.0.0.1:5200')}/?still&scene=${arg('scene')}&w=${w}&h=${h}&share=${arg('share', '0.75')}`); await p.waitForFunction(() => window.__engine || window.__failed, null, { timeout: 400000 });
const f = spawn('ffmpeg', ['-loglevel', 'error', '-y', '-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'mjpeg', '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '17', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', arg('out', 'film.mp4')], { stdio: ['pipe', 'inherit', 'inherit'] });
for (const c of CUTS) {
  const n = Math.round(c.s * fps), t0 = Date.now(), at = (t) => { const e = t < 0.12 ? (t * t) / 0.24 : t > 0.88 ? 0.88 - ((1 - t) * (1 - t)) / 0.24 : t - 0.06, u = e / 0.88; const o = { ...c.a }; for (const k of Object.keys(c.b)) o[k] = c.a[k] + (c.b[k] - c.a[k]) * u; o.x -= 830; o.z -= 2135; return o; };
  await p.evaluate(([v]) => { window.__engine.live.forget(); return window.__engine.frame(v, 1 / 60, 360); }, [at(0)]);
  for (let i = 0; i < n; i++) { let d = ''; for (let k = 0; k < sub; k++) { const v = at((i + k / sub) / n); if (k < sub - 1) await p.evaluate(([v, dt]) => { return window.__engine.frame(v, dt, 0, false); }, [v, 1 / fps / sub]); else d = await p.evaluate(([v, dt]) => window.__engine.frame(v, dt), [v, 1 / fps / sub]); } if (!f.stdin.write(Buffer.from(d, 'base64'))) await new Promise((r) => f.stdin.once('drain', r)); }
  console.log(`${c.name}: ${n} pictures in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
}
f.stdin.end(); await new Promise((r) => f.on('close', r)); await b.close();
