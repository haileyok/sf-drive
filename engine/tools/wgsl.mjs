/** Does the WGSL compile? Asks Chrome without the graphics card. node engine/tools/wgsl.mjs [surface family ...] */
import { createRequire } from 'node:module'; import { readFileSync, readdirSync } from 'node:fs'; import { join } from 'node:path';
const dir = join(import.meta.dirname, '../wgsl'), read = (f) => readFileSync(join(dir, f), 'utf8');
const { chromium } = createRequire(join(import.meta.dirname, '../../package.json'))('playwright-core');
const fams = process.argv.length > 2 ? process.argv.slice(2) : readdirSync(join(dir, 'surfaces')).filter((f) => f.endsWith('.wgsl')).map((f) => f.slice(0, -5));
const rays = read('rays.wgsl'), at = rays.indexOf('fn NAME('), twin = (n, s) => rays.slice(at).replaceAll('NAME', n).replaceAll('SHADOW', String(s));
const base = [read('lib.wgsl'), rays.slice(0, at), twin('closest', false), twin('shadow', true), read('hit.wgsl'), ...fams.map((f) => read(`surfaces/${f}.wgsl`)), `fn surface_any(h: Hit, m: Material) -> Surface { switch m.family { ${fams.map((f, i) => `case ${i + 1}u: { return surface_${f}(h, m); }`).join(' ')} default: { return surface_pbr(h, m); } } }\nfn surface(h: Hit, m: Material) -> Surface { var s = surface_any(h, m); if (any(s.emit > vec3f(0.0)) && !burns(m, h.x)) { s.emit = vec3f(0.0); } return s; }`, read('hair.wgsl'), read('light.wgsl')].join('\n');
const paths = `${base}\n${read('path.wgsl')}`, live = `${base}\n${read('live.wgsl')}`, mark = `${base}\n${read('mark.wgsl')}`;
const b = await chromium.launch({ channel: 'chromium', headless: true, args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=native', '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist', '--no-sandbox'] }), p = await b.newPage();
await p.route('**/*', (r) => r.fulfill({ contentType: 'text/html', body: '<p>' })); await p.goto('https://localhost/');
const res = await p.evaluate(async (list) => {
  let a = null; for (let k = 0; k < 5 && !a; k++) { a = await navigator.gpu?.requestAdapter().catch(() => null); if (!a) await new Promise((r) => setTimeout(r, 400)); } if (!a) return 'no adapter'; const d = await a.requestDevice(), o = [];
  for (const [name, code] of list) { const m = d.createShaderModule({ code }), i = await m.getCompilationInfo(), l = code.split('\n'); for (const x of i.messages) if (x.type === 'error') o.push(`${name} ${x.lineNum}:${x.linePos} ${x.message}\n    ${l[x.lineNum - 1].trim().slice(0, 260)}`); } return o;
}, [['paths', paths], ['live', live], ['mark', mark], ['sight', `${base}\n${read('sight.wgsl')}`], ['opening', `${base}\n${read('opening.wgsl')}`], ['clean', read('clean.wgsl') + read('hair.wgsl')], ['unit', read('unit.wgsl')], ['place', read('place.wgsl')], ['figure', read('figure.wgsl')], ['pictures', read('pictures.wgsl')], ['sky', read('sky.wgsl')], ['post', read('post.wgsl')]]);
await b.close(); if (typeof res === 'string' || res.length) { console.log(typeof res === 'string' ? res : res.slice(0, 12).join('\n')); process.exit(1); } console.log('all compile');
