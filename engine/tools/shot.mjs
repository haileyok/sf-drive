/** Pictures from the engine without a window. Runs through tools/gpu.sh.
 *   tools/gpu.sh node engine/tools/shot.mjs --scene first --out dir --size 1600x900 --passes 64 --shots "name:x=797&z=2193&h=1.7&yaw=135&hour=17;..." [--soft]
 *   live=60 in a shot: the live picture after 60 frames instead of the reference; dx, dz, dyaw ...: what is added in every frame; part=1..7: one part of the light */
import { createRequire } from 'node:module'; import { writeFileSync, mkdirSync } from 'node:fs'; import { join } from 'node:path';
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i < 0 ? d : process.argv[i + 1] ?? true; }, soft = process.argv.includes('--soft');
if (!soft && !process.env.GPU_JOB) { console.error('use tools/gpu.sh'); process.exit(2); }
const { chromium } = createRequire(join(import.meta.dirname, '../../package.json'))('playwright-core');
const args = soft ? ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=native', '--ignore-gpu-blocklist', '--no-sandbox'] : ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--use-webgpu-adapter=default', '--ignore-gpu-blocklist', '--disable-gpu-sandbox'];
const [w, h] = arg('size', '1600x900').split('x'), out = arg('out', '.'), passes = Number(arg('passes', 64)); mkdirSync(out, { recursive: true });
const b = await chromium.launch({ channel: 'chromium', headless: true, args }), p = await b.newPage({ viewport: { width: 800, height: 600 } });
p.on('console', (m) => /Context Provider|\[vite\]/.test(m.text()) || console.log('  ', m.text().slice(0, 1500))); p.on('pageerror', (e) => console.log('[pageerror]', e.message));
await p.goto(`${arg('url', 'http://127.0.0.1:5200')}/?still&scene=${arg('scene', 'columbus')}&w=${w}&h=${h}${arg('also', '')}`);
await p.waitForFunction(() => window.__engine || window.__failed, null, { timeout: 400000 }); const bad = await p.evaluate(() => window.__failed); if (bad) { console.log(bad); await b.close(); process.exit(1); }
for (const s of arg('shots', 'view:x=797').split(';').filter(Boolean)) {
  const [name, rest] = s.split(/:(.*)/), v = Object.fromEntries([...new URLSearchParams(rest)].map(([k, x]) => [k, Number(x)])); if ('x' in v) v.x -= 830; if ('z' in v) v.z -= 2135; const n = v.passes ?? passes; delete v.passes; if ('auto' in v) v.auto = !!v.auto;
  const png = process.argv.includes('--png'), type = png ? 'image/png' : 'image/jpeg', move = {}; for (const k of Object.keys(v)) if (k[0] === 'd' && k !== 'day') { move[k.slice(1)] = v[k]; delete v[k]; } const live = v.live; delete v.live;
  const r = live ? await p.evaluate(([v, n, m, t]) => window.__engine.liveShot(v, n, m, t), [v, live, move, type]) : await p.evaluate(([v, n, t]) => window.__engine.shot(v, n, t), [v, n, type]); writeFileSync(join(out, `${name}.${png ? 'png' : 'jpg'}`), Buffer.from(r.data, 'base64')); console.log(`${name}: ${r.ms.toFixed(1)} ms ${live ? `a frame, card ${Object.entries(r.times).map(([k, x]) => `${k} ${x.toFixed(2)}`).join(', ')}` : `a pass, ${n} passes`}, mean 2^${r.meter[1].toFixed(2)} cd/m2, exposure ${r.meter[2].toExponential(2)}${r.errors.length ? `, ${r.errors.length} errors` : ''}`);
}
await b.close();
