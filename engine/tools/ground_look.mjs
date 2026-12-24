/** Draws what tools/ground_look.py prepared, in Chrome's SwiftShader (no graphics card): node engine/tools/ground_look.mjs <bundle dir> <out.png>
 *  Run it through ground_look.py, which puts it in a sandbox without /dev/dri. */
import { createRequire } from 'node:module'; import { readFileSync, writeFileSync } from 'node:fs'; import { join, resolve } from 'node:path';
const here = import.meta.dirname, read = (f) => readFileSync(join(here, '../wgsl', f), 'utf8');
const { chromium } = createRequire(join(here, '../../package.json'))('playwright-core');
const [bundle, out] = process.argv.slice(2), meta = JSON.parse(readFileSync(join(bundle, 'meta.json'), 'utf8'));
const take = (name, src) => { const a = src.indexOf(`fn ${name}(`); let i = src.indexOf('{', a), depth = 0; for (; i < src.length; i++) { if (src[i] === '{') depth++; else if (src[i] === '}' && --depth === 0) break; } return src.slice(a, i + 1); };
const post = read('post.wgsl');
const code = [read('lib.wgsl'), readFileSync(join(here, 'ground_look.wgsl'), 'utf8'), read('hit.wgsl'), read('surfaces/ground.wgsl'), read('surfaces/water.wgsl'), take('film', post), take('shown', post)].join('\n');
const allowed = [resolve(bundle), ...meta.lists.flatMap((l) => l.files.map((f) => resolve(f)))];

// the sun as lib.wgsl's sun_at_hour has it (day 262)
const sunAt = (hour, day) => { const lat = 37.8 * Math.PI / 180, dec = -23.44 * Math.PI / 180 * Math.cos(2 * Math.PI * (day + 10) / 365), w = (hour - 13.15) / 24 * 2 * Math.PI; const v = [-Math.cos(dec) * Math.sin(w), Math.sin(lat) * Math.sin(dec) + Math.cos(lat) * Math.cos(dec) * Math.cos(w), Math.cos(lat) * Math.sin(dec) - Math.sin(lat) * Math.cos(dec) * Math.cos(w)]; const l = Math.hypot(...v); return v.map((x) => x / l); };
const sun = sunAt(meta.hour, 262), skyIrr = 0.2 * 0.6, exposure = Math.PI / (Math.max(sun[1], 0) + skyIrr) * 2 ** meta.ev;
const per = meta.cams.length > 1 ? 2 : 1, W = meta.w * per, H = meta.h * Math.ceil(meta.cams.length / per);

const b = await chromium.launch({ channel: 'chromium', headless: true, args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=native', '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist', '--no-sandbox', '--disable-gpu-watchdog'] });
const p = await b.newPage(); p.on('console', (m) => console.log('  ', m.text().slice(0, 600))); p.on('pageerror', (e) => console.log('[pageerror]', e.message));
await p.route('**/*', (r) => {
  const u = new URL(r.request().url());
  if (u.pathname === '/f') {
    const f = resolve(u.searchParams.get('p')); if (!allowed.some((a) => f === a || f.startsWith(a + '/'))) return r.fulfill({ status: 403 });
    const all = readFileSync(f), o = Number(u.searchParams.get('o') ?? 0), n = Number(u.searchParams.get('n') ?? all.length);
    return r.fulfill({ contentType: 'application/octet-stream', headers: { 'x-size': String(all.length) }, body: all.subarray(o, o + n) });      // in pieces: a large body closes the page
  }
  return r.fulfill({ contentType: 'text/html', body: '<p>' });
});
await p.goto('https://localhost/');
const t0 = Date.now();
const res = await p.evaluate(async ([code, meta, bundle, sun, exposure, W, H, per]) => {
  const get = async (f) => {
    const P = 1 << 24, first = await fetch(`/f?p=${encodeURIComponent(f)}&o=0&n=${P}`), size = Number(first.headers.get('x-size')), out = new Uint8Array(size);
    out.set(new Uint8Array(await first.arrayBuffer()), 0);
    for (let o = P; o < size; o += P) out.set(new Uint8Array(await (await fetch(`/f?p=${encodeURIComponent(f)}&o=${o}&n=${P}`)).arrayBuffer()), o);
    return out;
  };
  let a = null; for (let k = 0; k < 6 && !a; k++) { a = await navigator.gpu?.requestAdapter().catch(() => null); if (!a) await new Promise((r) => setTimeout(r, 400)); } if (!a) return { err: 'no adapter' };
  const L = a.limits, d = await a.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: L.maxStorageBufferBindingSize, maxBufferSize: L.maxBufferSize, maxSampledTexturesPerShaderStage: L.maxSampledTexturesPerShaderStage, maxStorageBuffersPerShaderStage: L.maxStorageBuffersPerShaderStage, maxTextureArrayLayers: L.maxTextureArrayLayers } });
  let lost = null; d.lost.then((i) => { lost = i.message; }); d.onuncapturederror = (e) => console.log('gpu error: ' + e.error.message);
  const m = d.createShaderModule({ code }), info = await m.getCompilationInfo(), lines = code.split('\n'), bad = info.messages.filter((x) => x.type === 'error');
  if (bad.length) return { err: bad.slice(0, 8).map((x) => `${x.lineNum}:${x.linePos} ${x.message}\n    ${lines[x.lineNum - 1]?.trim().slice(0, 200)}`).join('\n') };
  const B = GPUBufferUsage, T = GPUTextureUsage, S = GPUShaderStage.COMPUTE;
  const buf = (data, usage = B.STORAGE) => { const g = d.createBuffer({ size: Math.max(16, Math.ceil(data.byteLength / 16) * 16), usage: usage | B.COPY_DST }); d.queue.writeBuffer(g, 0, data); return g; };
  const verts = buf(await get(`${bundle}/verts.bin`)), tris = buf(await get(`${bundle}/tris.bin`)), words = buf(await get(`${bundle}/words.bin`)), grid = buf(await get(`${bundle}/grid.bin`)), spare = buf(new Uint32Array(4));
  const envA = new ArrayBuffer(400), ef = new Float32Array(envA), eu = new Uint32Array(envA);
  eu[28] = 0; eu[29] = meta.at_mat; eu[30] = 0; eu[31] = meta.at_tex; ef[40] = meta.hour; ef[42] = 0; ef[16] = sun[0]; ef[17] = sun[1]; ef[18] = sun[2];
  const env = buf(new Uint8Array(envA), B.UNIFORM);
  // the pictures: one list a size, each picture a layer with its mips
  const lists = [];
  for (const [c, l] of meta.lists.entries()) {
    const n = l.files.length, s = n ? l.size : 4, levels = n ? Math.log2(s) + 1 : 1;
    const t = d.createTexture({ size: [s, s, Math.max(1, n)], mipLevelCount: levels, format: 'rgba8unorm', viewFormats: ['rgba8unorm-srgb'], usage: T.TEXTURE_BINDING | T.COPY_DST });
    for (let k = 0; k < n; k++) {
      const raw = await get(l.files[k]); let off = 0;
      for (let lv = 0; lv < levels; lv++) { const z = s >> lv; d.queue.writeTexture({ texture: t, mipLevel: lv, origin: [0, 0, k] }, raw.subarray(off, off + z * z * 4), { bytesPerRow: z * 4, rowsPerImage: z }, [z, z, 1]); off += z * z * 4; }
      await d.queue.onSubmittedWorkDone();
    }
    lists.push(t);
  }
  const chance = d.createTexture({ size: [256, 256], format: 'rg8unorm', usage: T.TEXTURE_BINDING | T.COPY_DST }), dice = new Uint8Array(65536), two = new Uint8Array(131072);
  { let x = 0x9e3779b9; for (let i = 0; i < 65536; i++) { x ^= x << 13; x ^= x >>> 17; x ^= x << 5; dice[i] = x >>> 24; } for (let y = 0; y < 256; y++) for (let k = 0; k < 256; k++) { two[(y * 256 + k) * 2] = dice[y * 256 + k]; two[(y * 256 + k) * 2 + 1] = dice[((y + 17) & 255) * 256 + ((k + 37) & 255)]; } }
  d.queue.writeTexture({ texture: chance }, two, { bytesPerRow: 512 }, [256, 256]);
  const fine = d.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 8 });
  const l0 = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: S, buffer: { type: 'uniform' } }, ...[1, 2, 3, 4, 5].map((binding) => ({ binding, visibility: S, buffer: { type: 'read-only-storage' } }))] });
  const tex = (binding, dim = '2d-array') => ({ binding, visibility: S, texture: { viewDimension: dim } });
  const l1 = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: S, sampler: {} }, ...Array.from({ length: 14 }, (_, i) => tex(i + 1)), tex(17, '2d')] });     // (the sky and the far lamps are not read here: SwiftShader allows 16 pictures)
  const l2 = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: S, buffer: { type: 'uniform' } }, { binding: 1, visibility: S, buffer: { type: 'read-only-storage' } }, { binding: 2, visibility: S, buffer: { type: 'storage' } }] });
  const pipe = await d.createComputePipelineAsync({ layout: d.createPipelineLayout({ bindGroupLayouts: [l0, l1, l2] }), compute: { module: m, entryPoint: 'main' } });
  const g0 = d.createBindGroup({ layout: l0, entries: [env, verts, tris, spare, spare, words].map((x, binding) => ({ binding, resource: { buffer: x } })) });
  const g1 = d.createBindGroup({ layout: l1, entries: [{ binding: 0, resource: fine }, ...lists.map((t, i) => ({ binding: i + 1, resource: t.createView({ dimension: '2d-array', format: 'rgba8unorm-srgb' }) })), ...lists.map((t, i) => ({ binding: i + 8, resource: t.createView({ dimension: '2d-array', format: 'rgba8unorm' }) })), { binding: 17, resource: chance.createView() }] });
  const outB = d.createBuffer({ size: W * H * 4, usage: B.STORAGE | B.COPY_SRC }), lookB = d.createBuffer({ size: 128, usage: B.UNIFORM | B.COPY_DST });
  const g2 = d.createBindGroup({ layout: l2, entries: [{ binding: 0, resource: { buffer: lookB } }, { binding: 1, resource: { buffer: grid } }, { binding: 2, resource: { buffer: outB } }] });
  const fov = Math.tan(meta.fov * Math.PI / 360), STRIP = 8;
  for (const [ci, c] of meta.cams.entries()) {
    const ox = (ci % per) * meta.w, oy = Math.floor(ci / per) * meta.h;
    for (let y0 = 0; y0 < meta.h; y0 += STRIP) {
      const A = new ArrayBuffer(128), f = new Float32Array(A), u = new Uint32Array(A);
      f.set([...c.eye, W], 0); f.set([...c.right.map((x) => x * fov), 0], 4); f.set([...c.up.map((x) => x * fov * meta.h / meta.w), 0], 8); f.set([...c.ahead, 0], 12);
      f.set([...sun, exposure], 16); f.set([meta.grid[0], meta.grid[1], meta.grid[2], meta.top], 20); u.set([meta.grid[3], meta.grid[4], meta.w, meta.h], 24); u.set([meta.spp, y0, ox, oy], 28);
      d.queue.writeBuffer(lookB, 0, A);
      const e = d.createCommandEncoder(), pass = e.beginComputePass(); pass.setPipeline(pipe); pass.setBindGroup(0, g0); pass.setBindGroup(1, g1); pass.setBindGroup(2, g2);
      pass.dispatchWorkgroups(Math.ceil(meta.w / 8), STRIP / 8); pass.end(); d.queue.submit([e.finish()]);
      await d.queue.onSubmittedWorkDone(); if (lost) return { err: `lost: ${lost}` };
      if ((y0 / STRIP) % 16 === 0) console.log(`view ${ci + 1}: line ${y0} of ${meta.h}`);
    }
  }
  const rb = d.createBuffer({ size: W * H * 4, usage: B.MAP_READ | B.COPY_DST }), e = d.createCommandEncoder(); e.copyBufferToBuffer(outB, 0, rb, 0, W * H * 4); d.queue.submit([e.finish()]);
  await rb.mapAsync(GPUMapMode.READ); const px = new Uint8ClampedArray(rb.getMappedRange().slice(0));
  const cv = new OffscreenCanvas(W, H); cv.getContext('2d').putImageData(new ImageData(px, W, H), 0, 0);
  const blob = await cv.convertToBlob({ type: 'image/png' }), bytes = new Uint8Array(await blob.arrayBuffer());
  let s = ''; for (let i = 0; i < bytes.length; i += 32768) s += String.fromCharCode(...bytes.subarray(i, i + 32768)); return { png: btoa(s) };
}, [code, meta, resolve(bundle), sun, exposure, W, H, per]);
await b.close();
if (res.err) { console.log(res.err); process.exit(1); }
writeFileSync(out, Buffer.from(res.png, 'base64')); console.log(`${out}: ${W} x ${H}, ${meta.ntris} triangles, ${((Date.now() - t0) / 1000).toFixed(0)} s`);
