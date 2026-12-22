/** The sky map without the graphics card: draws wgsl/sky.wgsl in Chrome's SwiftShader at a reduced size and looks out of it like a camera, through
 *  the exposure and film of wgsl/post.wgsl. Run it in a sandbox without the card:
 *    bwrap --bind / / --dev /dev --proc /proc node engine/tools/sky_look.mjs --out sky.png --hour 9 --cloud 0.5 [--kind 0..3, left out: high cloud only] [--map 4096x1792] [--only: draw just the tiles the views see]
 *      [--views "yaw,pitch,fov;..."] [--size 480x270] [--ev 0] [--seed 7.3] [--wgsl other_sky.wgsl] [--time s]
 *      [--mist 0.35] [--count: samples per texel] [--tilecheck: tiles and blend give the same map] [--debug 2..5: the map itself, see sky.wgsl]
 *  yaw is the compass (degrees clockwise from north), pitch up; the views are put side by side, two to a row. */
import { createRequire } from 'node:module'; import { readFileSync, writeFileSync } from 'node:fs'; import { join } from 'node:path';
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i < 0 ? d : process.argv[i + 1]; };
const here = import.meta.dirname, read = (f) => readFileSync(join(here, '../wgsl', f), 'utf8');
const { chromium } = createRequire(join(here, '../../package.json'))('playwright-core');
const sky = arg('wgsl') ? readFileSync(arg('wgsl'), 'utf8') : read('sky.wgsl'), post = read('post.wgsl');
const take = (name, src = post) => { const a = src.indexOf(`fn ${name}(`); let i = src.indexOf('{', a), depth = 0; for (; i < src.length; i++) { if (src[i] === '{') depth++; else if (src[i] === '}' && --depth === 0) break; } return src.slice(a, i + 1); };
const lib = read('lib.wgsl'), skyUv = lib.match(/const SKY_UP = [^;]*;/)[0] + '\n' + take('sky_uv', lib), UP = Number(lib.match(/const SKY_UP = ([^;]*);/)[1]);
const film = [take('lum'), take('film'), take('shown')].join('\n');
const bin = readFileSync(join(here, '../../src/core/atmosphere.bin'));
const [mw, mh] = arg('map', '4096x1792').split('x').map(Number), [vw, vh] = arg('size', '480x270').split('x').map(Number);
const views = arg('views', '135,8,60;315,8,60;45,25,60;225,25,60').split(';').map((s) => s.split(',').map(Number));
const opt = { hour: Number(arg('hour', 17)), cloud: Number(arg('cloud', 0.35)), kind: Number(arg('kind', -1)), mist: Number(arg('mist', 0.35)), seed: Number(arg('seed', 7.3)), ev: Number(arg('ev', 0)), time: Number(arg('time', 0)), mw, mh, vw, vh, views,
  shape: Number(arg('shape', 128)), detail: Number(arg('detail', 64)), wmap: Number(arg('wmap', 1024)), count: process.argv.includes('--count'), tilecheck: process.argv.includes('--tilecheck'), debug: Number(arg('debug', 0)), only: process.argv.includes('--only'), UP };
const b = await chromium.launch({ channel: 'chromium', headless: true, args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=native', '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist', '--no-sandbox'] });
const p = await b.newPage(); p.on('console', (m) => console.log('  ', m.text().slice(0, 400)));
await p.route('**/*', (r) => r.fulfill({ contentType: 'text/html', body: '<p>' })); await p.goto('https://localhost/');
const res = await p.evaluate(async ([sky, film, bin64, o, skyUv]) => {
  let a = null; for (let k = 0; k < 6 && !a; k++) { a = await navigator.gpu?.requestAdapter().catch(() => null); if (!a) await new Promise((r) => setTimeout(r, 400)); } if (!a) return { err: 'no adapter' };
  const d = await a.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize, maxBufferSize: a.limits.maxBufferSize } });
  const check = async (label, code) => { const m = d.createShaderModule({ label, code }), i = await m.getCompilationInfo(), l = code.split('\n'), bad = i.messages.filter((x) => x.type === 'error'); if (bad.length) throw new Error(bad.slice(0, 6).map((x) => `${label} ${x.lineNum}:${x.linePos} ${x.message}\n    ${l[x.lineNum - 1]?.trim().slice(0, 200)}`).join('\n')); return m; };
  try {
    // the air tables as the renderer packs them
    const raw = Uint8Array.from(atob(bin64), (c) => c.charCodeAt(0)), f3 = new Float32Array(raw.buffer), n = (256 * 64 + 32 * 32), t = new Float32Array(n * 4); for (let k = 0; k < n; k++) { t[4 * k] = f3[3 * k]; t[4 * k + 1] = f3[3 * k + 1]; t[4 * k + 2] = f3[3 * k + 2]; t[4 * k + 3] = 1; }
    const tables = d.createBuffer({ size: t.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); d.queue.writeBuffer(tables, 0, t);
    // where the sun stands (engine/src/sun.ts) and the night as renderer.ts sets it
    const sunAt = (hour, day = 262) => { const lat = 37.8 * Math.PI / 180, dec = -23.44 * Math.PI / 180 * Math.cos((2 * Math.PI * (day + 10)) / 365), w = ((hour - 13.15) / 24) * 2 * Math.PI, y = Math.sin(lat) * Math.sin(dec) + Math.cos(lat) * Math.cos(dec) * Math.cos(w), e = -Math.cos(dec) * Math.sin(w), nn = Math.cos(lat) * Math.sin(dec) - Math.sin(lat) * Math.cos(dec) * Math.cos(w), l = Math.hypot(e, y, nn); return [e / l, y / l, nn / l]; };
    const s = sunAt(o.hour), k = Math.min(1, Math.max(0, (0.02 - s[1]) / 0.16));
    // the moon as sun.ts's moonAt has it
    const age = 10.5, E = 2 * Math.PI * age / 29.53, ma = sunAt(o.hour - E / (2 * Math.PI) * 24, 262 + E / (2 * Math.PI) * 365.25), al = 180 - E * 180 / Math.PI, ml = 0.32 * Math.pow(10, -0.4 * (0.026 * al + 4e-9 * al ** 4));
    const uni = new Float32Array(28); uni.set([...s, 0, ...ma, ml, o.cloud, 1.3, 1.1, o.seed, 0.011 * k, 0.0088 * k, 0.0075 * k, k > 0.5 ? (k - 0.5) * 2 : 0, o.kind, o.time, o.mist, o.hour]); new Uint32Array(uni.buffer).set([0, 1, 0, o.count ? 1 : o.debug], 20);
    const ub = d.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); d.queue.writeBuffer(ub, 0, uni);
    const map = d.createTexture({ size: [o.mw, o.mh], format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
    const sm = await check('sky', sky), pipe = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: sm, entryPoint: 'main' } });
    const fresh = sky.includes('fn noise(');                                  // the sky with noise textures and a weather map
    const ents = [{ binding: 0, resource: { buffer: ub } }, { binding: 1, resource: { buffer: tables } }, { binding: 2, resource: map.createView() }];
    let t0 = performance.now(), prepMs = 0;
    if (fresh) {
      const T3 = (n) => d.createTexture({ size: [n, n, n], dimension: '3d', format: 'rgba8unorm', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
      const shape = T3(o.shape), detail = T3(o.detail), weather = d.createTexture({ size: [o.wmap, o.wmap], format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
      const np = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: sm, entryPoint: 'noise' } }), wp = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: sm, entryPoint: 'weather' } });
      const e2 = d.createCommandEncoder(); let q = e2.beginComputePass(); q.setPipeline(np); q.setBindGroup(0, d.createBindGroup({ layout: np.getBindGroupLayout(0), entries: [{ binding: 7, resource: shape.createView() }, { binding: 8, resource: detail.createView() }] })); q.dispatchWorkgroups(o.shape / 4, o.shape / 4, o.shape / 4); q.end();
      q = e2.beginComputePass(); q.setPipeline(wp); q.setBindGroup(0, d.createBindGroup({ layout: wp.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: ub } }, { binding: 9, resource: weather.createView() }] })); q.dispatchWorkgroups(o.wmap / 8, o.wmap / 8); q.end();
      d.queue.submit([e2.finish()]); await d.queue.onSubmittedWorkDone(); prepMs = performance.now() - t0; t0 = performance.now();
      ents.push({ binding: 3, resource: shape.createView() }, { binding: 4, resource: detail.createView() }, { binding: 5, resource: d.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat' }) }, { binding: 6, resource: weather.createView() });
    }
    let enc = d.createCommandEncoder(), pass = enc.beginComputePass(); pass.setPipeline(pipe);
    const bg = d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: ents });
    if (!o.only) { pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(o.mw / 8), Math.ceil(o.mh / 8)); pass.end(); d.queue.submit([enc.finish()]); }
    else {                                                                   // only the tiles the views look at (the map as lib.wgsl reads it), in the order sky.wgsl numbers them
      pass.end(); d.queue.submit([enc.finish()]); const TS = 128, TX = o.mw / TS, NT = TX * (o.mh / TS), need = new Set(), u32 = new Uint32Array(uni.buffer, 80, 4), r = Math.PI / 180;
      for (const [yaw, pitch, fov] of o.views) { const cy = Math.cos(yaw * r), sy = Math.sin(yaw * r), cp = Math.cos(pitch * r), sp = Math.sin(pitch * r), th = Math.tan(fov * r / 2), tw = th * o.vw / o.vh;
        const fw = [sy * cp, sp, cy * cp], rt = [cy, 0, -sy], up = [fw[1] * rt[2] - fw[2] * rt[1], fw[2] * rt[0] - fw[0] * rt[2], fw[0] * rt[1] - fw[1] * rt[0]];
        for (let y = 0; y <= o.vh; y += 4) for (let x = 0; x <= o.vw; x += 4) { const qx = x / o.vw * 2 - 1, qy = y / o.vh * 2 - 1, dd = [0, 1, 2].map((j) => fw[j] + rt[j] * qx * tw - up[j] * qy * th), l = Math.hypot(...dd), e = Math.asin(Math.max(-1, Math.min(1, dd[1] / l))) / (Math.PI / 2);
          const u = Math.atan2(dd[0], dd[2]) / (2 * Math.PI) + 0.5, v = e >= 0 ? o.UP * (1 - Math.pow(e, 2 / 3)) : o.UP + (1 - o.UP) * Math.sqrt(-e);
          for (const du of [-2, 2]) for (const dv of [-2, 2]) { const i = Math.floor(((u * o.mw + du) % o.mw + o.mw) % o.mw / TS), j = Math.min(o.mh / TS - 1, Math.max(0, Math.floor((v * o.mh + dv) / TS))); need.add(j * TX + i); } } }
      for (const tj of need) { u32.set([tj < NT / 2 ? 2 * tj : 2 * (tj - NT / 2) + 1, TX, TS, o.count ? 1 : o.debug]); d.queue.writeBuffer(ub, 0, uni); const e = d.createCommandEncoder(), q = e.beginComputePass(); q.setPipeline(pipe); q.setBindGroup(0, bg); q.dispatchWorkgroups(TS / 8, TS / 8, 1); q.end(); d.queue.submit([e.finish()]); }
      console.log(`${need.size} of ${NT} tiles`); }
    await d.queue.onSubmittedWorkDone();
    const skyMs = performance.now() - t0;
    if (o.tilecheck) {                                                       // the map drawn again in tiles of 128, 8 a dispatch as renderer.ts does, then blended: same as at once?
      const mk = () => d.createTexture({ size: [o.mw, o.mh], format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
      const m2 = mk(), m3 = mk(), TS = 128, TX = o.mw / TS, NT = TX * (o.mh / TS), u32 = new Uint32Array(uni.buffer, 80, 4), bg2 = d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: ents.map((e) => e.binding === 2 ? { binding: 2, resource: m2.createView() } : e) });
      for (let k = 0; k < NT; k += 8) { u32.set([k, TX, TS, 0]); d.queue.writeBuffer(ub, 0, uni); const e = d.createCommandEncoder(), q = e.beginComputePass(); q.setPipeline(pipe); q.setBindGroup(0, bg2); q.dispatchWorkgroups(TS / 8, TS / 8, Math.min(8, NT - k)); q.end(); d.queue.submit([e.finish()]); }
      const bp = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: sm, entryPoint: 'blend' } }); uni[24] = 0.5; d.queue.writeBuffer(ub, 0, uni);
      { const e = d.createCommandEncoder(), q = e.beginComputePass(); q.setPipeline(bp); q.setBindGroup(0, d.createBindGroup({ layout: bp.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: ub } }, { binding: 2, resource: m3.createView() }, { binding: 10, resource: map.createView() }, { binding: 11, resource: m2.createView() }] })); q.dispatchWorkgroups(o.mw / 8, o.mh / 8); q.end(); d.queue.submit([e.finish()]); }
      const read = async (t) => { const row = o.mw * 8, b = d.createBuffer({ size: row * o.mh, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), e = d.createCommandEncoder(); e.copyTextureToBuffer({ texture: t }, { buffer: b, bytesPerRow: row }, [o.mw, o.mh]); d.queue.submit([e.finish()]); await b.mapAsync(GPUMapMode.READ); return new Uint16Array(b.getMappedRange()).slice(); };
      const [A, B, C] = [await read(map), await read(m2), await read(m3)]; let dab = 0, dac = 0; for (let i = 0; i < A.length; i++) { if (A[i] !== B[i]) dab++; if (A[i] !== C[i]) dac++; }
      return { tilecheck: { texels: A.length / 4, differ_tiles: dab, differ_blend: dac }, skyMs, prepMs };
    }
    if (o.count || o.debug) {                                                // samples per texel over the upper half of the map; or the map itself as a picture
      const row = o.mw * 8, rb2 = d.createBuffer({ size: row * o.mh, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), e3 = d.createCommandEncoder();
      e3.copyTextureToBuffer({ texture: map }, { buffer: rb2, bytesPerRow: row }, [o.mw, o.mh]); d.queue.submit([e3.finish()]); await rb2.mapAsync(GPUMapMode.READ); const h16 = new Uint16Array(rb2.getMappedRange());
      const half = (u) => { const e = (u >> 10) & 31, m = u & 1023, sg = u >> 15 ? -1 : 1; return e === 0 ? sg * m * 2 ** -24 : e === 31 ? NaN : sg * (1 + m / 1024) * 2 ** (e - 15); };
      if (o.debug) { const cv = new OffscreenCanvas(o.mw, o.mh), cx = cv.getContext('2d'), img = cx.createImageData(o.mw, o.mh); for (let i = 0; i < o.mw * o.mh; i++) { for (let c = 0; c < 3; c++) img.data[4 * i + c] = Math.round(Math.min(1, Math.max(0, half(h16[i * 4 + c]))) * 255); img.data[4 * i + 3] = 255; }
        cx.putImageData(img, 0, 0); const blob = await cv.convertToBlob({ type: 'image/png' }), buf = new Uint8Array(await blob.arrayBuffer()); let s64 = ''; for (let i = 0; i < buf.length; i += 32768) s64 += String.fromCharCode(...buf.subarray(i, i + 32768)); return { png: s64 && btoa(s64), skyMs, prepMs, mean: 0, sun: s }; }
      let sn = 0, sl = 0, mx = 0, c = 0; for (let y = 0; y < o.mh / 2; y++) for (let x = 0; x < o.mw; x++) { const i = (y * o.mw + x) * 4, a = half(h16[i]), b = half(h16[i + 1]); sn += a; sl += b; mx = Math.max(mx, a + b * 0.5); c++; }
      return { counts: { view: sn / c, light: sl / c, max: mx }, skyMs, prepMs };
    }
    // look out of the map: compass yaw, pitch, height of the picture fov; the map as lib.wgsl reads it
    const look = await check('look', `${film}
const PI = 3.14159265359;
struct V { yaw: f32, pitch: f32, fov: f32, ex: f32, w: u32, h: u32, ox: u32, oy: u32, W: u32, mode: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> v: V; @group(0) @binding(1) var m: texture_2d<f32>; @group(0) @binding(2) var smp: sampler; @group(0) @binding(3) var<storage, read_write> o: array<vec4f>;
${skyUv}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= v.w || g.y >= v.h) { return; }
  let r = PI / 180.0; let cy = cos(v.yaw * r); let sy = sin(v.yaw * r); let cp = cos(v.pitch * r); let sp = sin(v.pitch * r); let th = tan(v.fov * r / 2.0); let tw = th * f32(v.w) / f32(v.h);
  let fw = vec3f(sy * cp, sp, cy * cp); let rt = vec3f(cy, 0.0, -sy); let up = cross(fw, rt);
  let q = (vec2f(g.xy) + 0.5) / vec2f(f32(v.w), f32(v.h)) * 2.0 - 1.0; let d = normalize(fw + rt * q.x * tw - up * q.y * th);
  let c = textureSampleLevel(m, smp, sky_uv(d), 0.0).rgb; let at = (v.oy + g.y) * v.W + v.ox + g.x;
  if (v.mode == 0u) { o[at] = vec4f(c, 1.0); } else { o[at] = vec4f(shown(min(film(c * v.ex), vec3f(1.0))), 1.0); }
}`);
    const lp = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: look, entryPoint: 'main' } });
    const cols = Math.min(2, o.views.length), rows = Math.ceil(o.views.length / cols), W = cols * o.vw, H = rows * o.vh;
    const ob = d.createBuffer({ size: W * H * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }), rb = d.createBuffer({ size: W * H * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const smp = d.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat' });
    const run = async (mode, ex) => {
      enc = d.createCommandEncoder();
      o.views.forEach(([yaw, pitch, fov], i) => { const vb = d.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }), dv = new DataView(new ArrayBuffer(48));
        [yaw, pitch, fov, ex].forEach((x, j) => dv.setFloat32(4 * j, x, true)); [o.vw, o.vh, (i % cols) * o.vw, Math.floor(i / cols) * o.vh, W, mode, 0, 0].forEach((x, j) => dv.setUint32(16 + 4 * j, x, true)); d.queue.writeBuffer(vb, 0, dv.buffer);
        const ps = enc.beginComputePass(); ps.setPipeline(lp); ps.setBindGroup(0, d.createBindGroup({ layout: lp.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: vb } }, { binding: 1, resource: map.createView() }, { binding: 2, resource: smp }, { binding: 3, resource: { buffer: ob } }] })); ps.dispatchWorkgroups(Math.ceil(o.vw / 8), Math.ceil(o.vh / 8)); ps.end(); });
      enc.copyBufferToBuffer(ob, 0, rb, 0, W * H * 16); d.queue.submit([enc.finish()]); await rb.mapAsync(GPUMapMode.READ); const f = new Float32Array(rb.getMappedRange().slice(0)); rb.unmap(); return f;
    };
    // the meter of post.wgsl, simplified: mean of the logarithms over the middle of the brightnesses
    const hdr = await run(0, 1), ls = []; for (let i = 0; i < W * H; i += 7) ls.push(Math.log2(Math.max(1e-5, 0.2126 * hdr[4 * i] + 0.7152 * hdr[4 * i + 1] + 0.0722 * hdr[4 * i + 2]))); ls.sort((x, y) => x - y);
    const mid = ls.slice(Math.floor(ls.length * 0.35), Math.floor(ls.length * 0.92)), mean = mid.reduce((x, y) => x + y, 0) / mid.length;
    const key = 0.27 * 2 ** Math.min(0.15, Math.max(-2.7, (mean - 10) * 0.19)), ex = key / 2 ** mean * 2 ** -o.ev;
    const ldr = await run(1, ex), cv = new OffscreenCanvas(W, H), cx = cv.getContext('2d'), img = cx.createImageData(W, H);
    for (let i = 0; i < W * H; i++) for (let c = 0; c < 3; c++) img.data[4 * i + c] = Math.round(Math.min(1, Math.max(0, ldr[4 * i + c])) * 255); for (let i = 0; i < W * H; i++) img.data[4 * i + 3] = 255;
    cx.putImageData(img, 0, 0); const blob = await cv.convertToBlob({ type: 'image/png' }), buf = new Uint8Array(await blob.arrayBuffer()); let s64 = ''; for (let i = 0; i < buf.length; i += 32768) s64 += String.fromCharCode(...buf.subarray(i, i + 32768));
    return { png: btoa(s64), skyMs, prepMs, mean, sun: s };
  } catch (e) { return { err: String(e.message || e) }; }
}, [sky, film, bin.toString('base64'), opt, skyUv]);
await b.close();
if (res.err) { console.log(res.err); process.exit(1); }
if (res.tilecheck) { console.log(`> tiles: ${JSON.stringify(res.tilecheck)}`); process.exit(0); }
if (res.counts) { console.log(`> samples per texel of the upper half: ${res.counts.view.toFixed(1)} along the view, ${res.counts.light.toFixed(1)} towards the sun (most: ${res.counts.max.toFixed(0)}); map ${(res.skyMs / 1000).toFixed(1)} s`); process.exit(0); }
writeFileSync(arg('out', 'sky.png'), Buffer.from(res.png, 'base64'));
console.log(`> ${arg('out', 'sky.png')}: map ${mw}x${mh} drawn in ${(res.skyMs / 1000).toFixed(1)} s (SwiftShader; noise and weather ${((res.prepMs ?? 0) / 1000).toFixed(1)} s), sun ${res.sun.map((x) => x.toFixed(2)).join(' ')}, mean log2 ${res.mean.toFixed(2)}`);
