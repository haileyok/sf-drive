/**
 * Reads one of our GLBs and adds its meshes and materials to a Part (engine/export/part.mjs).
 *
 *   import { Part } from './part.mjs';
 *   import { addGlb, readManifest } from './glb.mjs';
 *   const part = new Part('props'), man = readManifest('~/scratch-ref/sf-drive/round7/assets/props');
 *   const { meshes } = await addGlb(part, `${man.dir}/hydrant.v0.v0.glb`, { nodes: ['hydrant.v0.v0.l0'], materials: man.materials });
 *   part.instance(meshes.get('hydrant.v0.v0.l0'), [1,0,0,x, 0,1,0,y, 0,0,1,z]);
 *
 * What it understands: EXT_meshopt_compression (with its filters), KHR_mesh_quantization, node trees (all transforms are baked into the vertices),
 * pictures inside the file (EXT_texture_webp, PNG, JPEG), KHR_materials_emissive_strength, _transmission, _diffuse_transmission. KTX2 pictures are not
 * read (none of ours have them); such a material gets its factors only, and a warning.
 *
 * Frame: the game's, which is the contract's: a glTF file is mirrored in x (as Babylon does for its left-handed world, see src/props-dev/glb.ts), the
 * triangles turn the other way round, and the normals follow. Positions stay in the model's own frame; place them with instances.
 *
 * Materials: by the slot name of the glTF material, looked up in `materials` (the "materials" of a props manifest.json or trees.*.json: colour, normal, orm,
 * roughness, metallic, alpha, cutoff, emissive, translucency), else from the glTF material itself. Each picture is taken from its full-size source in
 * Blender's work folders where one exists and shows the same thing (engine/export/glb_pictures.py); normal + roughness + metal become one `detail` picture;
 * baked occlusion is dropped. Flags: a cutoff (glTF: MASK) -> cutout; leaves and translucency -> thin, p[0] = share through (0.3..0.5); a flat colour
 * with an alpha (glTF: BLEND without a picture, or transmission) -> glass, base = what comes through. Glass with vertex colours (our car panes: colour and
 * opacity per pane) becomes one glass material per colour, and its vertices white. Otherwise the vertex colour stays as `col` (a tint; none of ours carry
 * occlusion). Glowing slots get `emit` in cd/m² (NITS); kerb_deep's glow was a painted-in light and is dropped. Lamps, lenses, head and tail lamps are left
 * dark: whoever places them knows whether they are on (override).
 * `override(slot, material, gltfMaterial)` has the last word on each material, e.g. to light a lens.
 */
import { readFileSync, existsSync, mkdirSync, writeFileSync, readdirSync, statSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { join, dirname, basename, extname } from 'node:path';
import { homedir } from 'node:os';
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { MeshoptDecoder } = require('meshoptimizer');

const HOME = homedir();
export const PYTHON = process.env.SF_PYTHON ?? join(HOME, 'scratch-ref/sf-drive/venv/bin/python');
export const CACHE = process.env.SF_ENGINE_CACHE ?? join(HOME, 'scratch-ref/sf-drive/engine/cache/glb');
/** Where Blender left the pictures at full size (only folders called tex or t2 below these count). */
export const SOURCES = [join(HOME, 'scratch-ref/sf-drive/work/props'), join(HOME, 'scratch-ref/sf-drive/work_g/props'), join(HOME, 'scratch-ref/sf-drive/work/landmarks')].filter(existsSync);
const HERE = dirname(new URL(import.meta.url).pathname);

const TYPES = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array };
const MOST = { 5120: 127, 5121: 255, 5122: 32767, 5123: 65535, 5125: 1, 5126: 1 };
const SIZE = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };

/** Opens a GLB: its JSON, its binary chunk, and a reader for accessors that undoes meshopt and quantization. */
export async function openGlb(file) {
  // the last few files opened stay open: a run of many tiles opens the same forms again and again
  const known = OPEN.get(file);
  if (known) { OPEN.delete(file); OPEN.set(file, known); return known; }
  const p = readGlb(file);
  OPEN.set(file, p);
  if (OPEN.size > 96) OPEN.delete(OPEN.keys().next().value);
  return p;
}
const OPEN = new Map();
async function readGlb(file) {
  await MeshoptDecoder.ready;
  const buf = readFileSync(file);
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  if (dv.getUint32(0, true) !== 0x46546c67) throw new Error(`${file}: not a GLB`);
  let json = null, bin = null;
  for (let at = 12; at < dv.byteLength;) {
    const len = dv.getUint32(at, true), type = dv.getUint32(at + 4, true), body = buf.subarray(at + 8, at + 8 + len);
    if (type === 0x4e4f534a) json = JSON.parse(body.toString('utf8'));
    else if (type === 0x004e4942) bin = body;
    at += 8 + len;
  }
  const g = json, views = new Map();
  const viewBytes = (i) => {
    if (views.has(i)) return views.get(i);
    const v = g.bufferViews[i], x = v.extensions?.EXT_meshopt_compression;
    let r;
    if (x) {
      const out = new Uint8Array(x.count * x.byteStride);
      MeshoptDecoder.decodeGltfBuffer(out, x.count, x.byteStride, bin.subarray(x.byteOffset ?? 0, (x.byteOffset ?? 0) + x.byteLength), x.mode, x.filter ?? 'NONE');
      r = { bytes: out, stride: x.mode === 'ATTRIBUTES' ? x.byteStride : 0 };
    } else r = { bytes: bin.subarray(v.byteOffset ?? 0, (v.byteOffset ?? 0) + v.byteLength), stride: v.byteStride ?? 0 };
    views.set(i, r);
    return r;
  };
  /** An accessor as plain numbers: floats (normalized ones scaled to -1..1 or 0..1), or Uint32 for indices. */
  const read = (i, asIndex = false) => {
    const a = g.accessors[i], T = TYPES[a.componentType], n = SIZE[a.type], one = n * T.BYTES_PER_ELEMENT;
    if (a.sparse) throw new Error(`${file}: sparse accessors are not read`);
    const { bytes, stride } = viewBytes(a.bufferView), step = stride || one, from = a.byteOffset ?? 0;
    const raw = new Uint8Array(a.count * one);
    if (step === one) raw.set(bytes.subarray(from, from + a.count * one));
    else for (let k = 0; k < a.count; k++) raw.set(bytes.subarray(from + k * step, from + k * step + one), k * one);
    const src = new T(raw.buffer);
    if (asIndex) return Uint32Array.from(src);
    const out = new Float32Array(src.length), f = a.normalized ? 1 / MOST[a.componentType] : 1;
    for (let k = 0; k < src.length; k++) out[k] = a.normalized ? Math.max(src[k] * f, -1) : src[k];
    return { data: out, size: n };
  };
  const image = (i) => {
    const im = g.images[i];
    if (im.uri) return { bytes: readFileSync(join(dirname(file), decodeURIComponent(im.uri))), ext: extname(im.uri), name: im.name };
    const v = g.bufferViews[im.bufferView];
    const ext = { 'image/webp': '.webp', 'image/png': '.png', 'image/jpeg': '.jpg', 'image/ktx2': '.ktx2' }[im.mimeType] ?? '.bin';
    return { bytes: bin.subarray(v.byteOffset ?? 0, (v.byteOffset ?? 0) + v.byteLength), ext, name: im.name };
  };
  return { file, json: g, read, image };
}

const mul = (a, b) => { // 4x4, column-major as in glTF
  const o = new Array(16).fill(0);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return o;
};
const local = (n) => {
  if (n.matrix) return n.matrix.slice();
  const [x, y, z, w] = n.rotation ?? [0, 0, 0, 1], [sx, sy, sz] = n.scale ?? [1, 1, 1], [tx, ty, tz] = n.translation ?? [0, 0, 0];
  return [
    (1 - 2 * (y * y + z * z)) * sx, 2 * (x * y + z * w) * sx, 2 * (x * z - y * w) * sx, 0,
    2 * (x * y - z * w) * sy, (1 - 2 * (x * x + z * z)) * sy, 2 * (y * z + x * w) * sy, 0,
    2 * (x * z + y * w) * sz, 2 * (y * z - x * w) * sz, (1 - 2 * (x * x + y * y)) * sz, 0,
    tx, ty, tz, 1];
};
/** The normal matrix (inverse transpose of the upper 3x3), row-major 3x3. */
const normalMatrix = (m) => {
  const a = m[0], b = m[4], c = m[8], d = m[1], e = m[5], f = m[9], g = m[2], h = m[6], i = m[10];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g, D = -(b * i - c * h), E = a * i - c * g, F = -(a * h - b * g), G = b * f - c * e, H = -(a * f - c * d), I = a * e - b * d;
  return [A, B, C, D, E, F, G, H, I]; // cofactors: the inverse transpose up to a factor; the normals are normalized after
};

/**
 * Every node with a mesh, its transforms baked in, in the game's frame. Returns [{ name, prims: [{ material, pos, nrm, uv, col, idx }] }].
 * `want(name)` chooses nodes (default all).
 */
export function flatten(glb, want = () => true) {
  const g = glb.json, out = [];
  const walk = (i, parent) => {
    const n = g.nodes[i], m = mul(parent, local(n));
    if (n.mesh !== undefined && want(n.name ?? `node${i}`)) out.push({ name: n.name ?? `node${i}`, prims: g.meshes[n.mesh].primitives.map((p) => prim(glb, p, m)) });
    for (const c of n.children ?? []) walk(c, m);
  };
  const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  const roots = g.scenes?.[g.scene ?? 0]?.nodes ?? g.nodes.map((_, i) => i).filter((i) => !g.nodes.some((n) => n.children?.includes(i)));
  for (const r of roots) walk(r, I);
  return out;
}

function prim(glb, p, m) {
  if ((p.mode ?? 4) !== 4) throw new Error(`${glb.file}: only triangle lists are read`);
  const P = glb.read(p.attributes.POSITION).data, nv = P.length / 3, pos = new Float32Array(nv * 3), nrm = new Float32Array(nv * 3);
  for (let v = 0; v < nv * 3; v += 3) {
    const x = P[v], y = P[v + 1], z = P[v + 2];
    pos[v] = -(m[0] * x + m[4] * y + m[8] * z + m[12]); // mirrored in x: the game's frame
    pos[v + 1] = m[1] * x + m[5] * y + m[9] * z + m[13];
    pos[v + 2] = m[2] * x + m[6] * y + m[10] * z + m[14];
  }
  const N = p.attributes.NORMAL !== undefined ? glb.read(p.attributes.NORMAL).data : null, k = normalMatrix(m);
  for (let v = 0; v < nv * 3; v += 3) {
    if (!N) { nrm[v + 1] = 1; continue; }
    const x = N[v], y = N[v + 1], z = N[v + 2];
    const a = -(k[0] * x + k[1] * y + k[2] * z), b = k[3] * x + k[4] * y + k[5] * z, c = k[6] * x + k[7] * y + k[8] * z, l = Math.hypot(a, b, c);
    if (l > 1e-12) { nrm[v] = a / l; nrm[v + 1] = b / l; nrm[v + 2] = c / l; } else nrm[v + 1] = 1; // triangles without an area have none
  }
  let uv = null, col = null;
  if (p.attributes.TEXCOORD_0 !== undefined) uv = glb.read(p.attributes.TEXCOORD_0).data;
  if (p.attributes.COLOR_0 !== undefined) {
    const C = glb.read(p.attributes.COLOR_0), n = C.size;
    col = new Uint8Array(nv * 4).fill(255);
    // glTF vertex colours are linear; the contract's `col` is sRGB
    for (let v = 0; v < nv; v++) for (let c = 0; c < n; c++) col[v * 4 + c] = Math.round((c < 3 ? toSrgb(C.data[v * n + c]) : C.data[v * n + c]) * 255);
  }
  let idx = p.indices !== undefined ? glb.read(p.indices, true) : Uint32Array.from({ length: nv }, (_, i) => i);
  if (!(idx instanceof Uint32Array)) idx = Uint32Array.from(idx);
  for (let t = 0; t < idx.length; t += 3) { const s = idx[t + 1]; idx[t + 1] = idx[t + 2]; idx[t + 2] = s; } // the mirror turns the winding round
  return { material: p.material ?? -1, pos, nrm, uv, col, idx };
}

const toLinear = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const toSrgb = (c) => { c = Math.min(Math.max(c, 0), 1); return c <= 0.0031308 ? c * 12.92 : 1.055 * c ** (1 / 2.4) - 0.055; };
const hex = (s) => [1, 3, 5].map((i) => toLinear(parseInt(s.slice(i, i + 2), 16) / 255));
/** Reflectance within the contract's bounds (0.02..0.85), keeping the hue. */
export const reflectance = (c) => { const top = Math.max(...c); const k = top > 0.85 ? 0.85 / top : 1; return c.map((v) => Math.min(Math.max(v * k, 0.02), 0.85)); };
const round = (a, d = 4) => a.map((v) => +v.toFixed(d));

/** Light the old renderer painted in that is no light at all, by slot: dropped. Glowing slots and what they shine with, in cd/m² for an emissive of 1. */
const FAKE_GLOW = new Set(['kerb_deep']);
const NITS = { kerb_lit: 300, sign_led: 1500, cab_light: 200 };

/** A props manifest (or a trees json) in one: its folder, kinds, looks and the materials of both. */
export function readManifest(dir, { trees = true } = {}) {
  dir = dir.replace(/^~/, HOME);
  const m = JSON.parse(readFileSync(join(dir, 'manifest.json'), 'utf8'));
  const out = { dir, kinds: { ...m.kinds }, looks: { ...m.looks }, materials: { ...m.materials } };
  if (trees) {
    const t = readdirNewest(dir, /^trees\.[0-9a-f]+\.json$/);
    if (t) { const j = JSON.parse(readFileSync(join(dir, t), 'utf8')); Object.assign(out.kinds, j.kinds); Object.assign(out.looks, j.looks); Object.assign(out.materials, j.materials); out.trees = t; }
  }
  return out;
}
function readdirNewest(dir, re) {
  const f = readdirSync(dir).filter((n) => re.test(n));
  f.sort((a, b) => statSync(join(dir, b)).mtimeMs - statSync(join(dir, a)).mtimeMs);
  return f[0];
}

/** The finest form of a kind: its file and its node (manifest kinds entry: near file if there is one, lods[0]). */
export function finest(man, key) {
  const k = man.kinds[key];
  if (!k) throw new Error(`no kind ${key}`);
  return { file: join(man.dir, k.near ?? k.glb), node: k.lods[0].node, kind: k };
}

const perPart = new WeakMap();
function store(part) {
  if (!perPart.has(part)) perPart.set(part, { materials: new Map(), pictures: new Map(), glass: new Map(), panes: new Map(), same: new Map() });
  return perPart.get(part);
}

/** By default, of every form the finest level in the file: `x.l1` when there is no `x.l0`, and every node without a level. */
function finestNodes(glb) {
  const best = new Map();
  for (const n of glb.json.nodes) {
    if (n.mesh === undefined || !n.name) continue;
    const m = /^(.*)\.l(\d+)$/.exec(n.name), stem = m ? m[1] : n.name, l = m ? +m[2] : -1;
    if (!best.has(stem) || l < best.get(stem)[1]) best.set(stem, [n.name, l]);
  }
  const keep = new Set([...best.values()].map((v) => v[0]));
  return (n) => keep.has(n) || !glb.json.nodes.some((x) => x.name === n);
}

/** Puts a picture into the part under a name that tells where it came from, once. */
function picture(part, file, tag) {
  const s = store(part);
  if (!s.pictures.has(file)) {
    const base = basename(file).replace(/\.[0-9a-f]{8}(?=\.)/, '');
    const h = createHash('sha1').update(file).digest('hex').slice(0, 6);
    s.pictures.set(file, part.picture(file, `${tag ? tag + '_' : ''}${base.replace(/(\.[^.]+)$/, `.${h}$1`)}`));
  }
  return s.pictures.get(file);
}

/**
 * Adds the chosen nodes of a GLB to `part`, one mesh per node (all primitives together, one material per triangle).
 * opts.nodes: array of node names, a RegExp or a function; default: the finest form of each (.l0, or nodes without a level).
 * opts.materials: slot -> manifest material; opts.tex: folder the manifest's `tex/...` paths are in (default: the GLB's folder).
 * opts.sources: folders with full-size pictures (default SOURCES). opts.override(slot, m, gltfMaterial) -> m. opts.prefix: before every mesh name.
 * opts.cut(node) -> [{ name, inside(x, y, z) }]: triangles with all corners inside go into a mesh of their own, `${node} ${name}` in the returned map.
 * opts.col: false leaves the vertex colours out (our trees carry wind data in them, not a tint).
 * opts.reshape(node, {pos, nrm, uv, col, idx, m16}, partMaterials) -> the same, changed (or as it was): before cutting and storing.
 * opts.tag: materials are made anew for each tag (so that override can differ, e.g. a lit lens); materials that come out the same are shared anyway.
 * Returns { meshes: Map(node -> mesh number), materials: Map(slot -> material number), tris }.
 */
export async function addGlb(part, file, opts = {}) {
  file = file.replace(/^~/, HOME);
  const glb = await openGlb(file);
  const want = typeof opts.nodes === 'function' ? opts.nodes : opts.nodes instanceof RegExp ? (n) => opts.nodes.test(n) : opts.nodes ? ((s) => (n) => s.has(n))(new Set(opts.nodes)) : finestNodes(glb);
  const nodes = flatten(glb, want);
  const g = glb.json, slotOf = (i) => (i < 0 ? 'default' : (g.materials[i].name ?? `material${i}`).replace(/\.\d+$/, ''));
  const used = [...new Set(nodes.flatMap((n) => n.prims.map((p) => p.material)))];
  const mats = materials(part, glb, used.map((i) => ({ i, slot: slotOf(i) })), opts);
  const meshes = new Map();
  let tris = 0;
  for (const n of nodes) {
    let nv = n.prims.reduce((s, p) => s + p.pos.length / 3, 0), nt = n.prims.reduce((s, p) => s + p.idx.length / 3, 0);
    if (!nt) continue;
    let pos = new Float32Array(nv * 3), nrm = new Float32Array(nv * 3), idx = new Uint32Array(nt * 3), m16 = new Uint16Array(nt);
    const anyUv = n.prims.some((p) => p.uv), anyCol = opts.col !== false && n.prims.some((p) => p.col);
    let uv = anyUv ? new Float32Array(nv * 2) : null, col = anyCol ? new Uint8Array(nv * 4).fill(255) : null;
    let v0 = 0, t0 = 0;
    for (const p of n.prims) {
      const c = p.pos.length / 3, t = p.idx.length / 3;
      pos.set(p.pos, v0 * 3); nrm.set(p.nrm, v0 * 3);
      if (p.uv) uv.set(p.uv, v0 * 2);
      if (p.col && col) col.set(p.col, v0 * 4);
      for (let k = 0; k < t * 3; k++) idx[t0 * 3 + k] = p.idx[k] + v0;
      const mn = mats.get(p.material), glass = p.col && store(part).glass.get(mn);
      if (glass && col) paneMaterials(part, mn, glass, p, m16, t0, col, v0);
      else m16.fill(mn, t0, t0 + t);
      v0 += c; t0 += t;
    }
    if (opts.reshape) { // a hook that changes a node's geometry before it is cut and stored (props_leaves.mjs: finer leaves near the camera)
      const g2 = opts.reshape(n.name, { pos, nrm, uv, col, idx, m16 }, part.json.materials);
      if (g2 && g2.idx !== idx) { ({ pos, nrm, uv, col, idx, m16 } = g2); nv = pos.length / 3; nt = idx.length / 3; }
    }
    const put = (name, P, N, U, C, I, M) => { const one = M.every((x) => x === M[0]); meshes.set(name, part.mesh({ name: (opts.prefix ?? '') + name, pos: P, nrm: N, uv: U, col: C, idx: I, ...(one ? { mat: M[0] } : { mats: M }) })); };
    const cuts = opts.cut?.(n.name) ?? [];
    if (!cuts.length) put(n.name, pos, nrm, uv, col, idx, m16);
    else {
      // pieces cut out to be placed on their own (a car's front wheels, to be turned): every triangle with all three corners inside
      const group = new Uint8Array(nt);
      for (let t = 0; t < nt; t++)
        for (let k = 0; k < cuts.length && !group[t]; k++) {
          let all = true;
          for (let c = 0; c < 3 && all; c++) { const v = idx[t * 3 + c] * 3; all = cuts[k].inside(pos[v], pos[v + 1], pos[v + 2]); }
          if (all) group[t] = k + 1;
        }
      for (let g = 0; g <= cuts.length; g++) {
        const ts = []; for (let t = 0; t < nt; t++) if (group[t] === g) ts.push(t);
        if (!ts.length) continue;
        const map = new Int32Array(nv).fill(-1), order = [];
        for (const t of ts) for (let c = 0; c < 3; c++) { const v = idx[t * 3 + c]; if (map[v] < 0) { map[v] = order.length; order.push(v); } }
        const P = new Float32Array(order.length * 3), N = new Float32Array(order.length * 3), U = uv && new Float32Array(order.length * 2), C = col && new Uint8Array(order.length * 4);
        order.forEach((v, i) => { P.set(pos.subarray(v * 3, v * 3 + 3), i * 3); N.set(nrm.subarray(v * 3, v * 3 + 3), i * 3); if (U) U.set(uv.subarray(v * 2, v * 2 + 2), i * 2); if (C) C.set(col.subarray(v * 4, v * 4 + 4), i * 4); });
        const I = new Uint32Array(ts.length * 3), M = new Uint16Array(ts.length);
        ts.forEach((t, i) => { for (let c = 0; c < 3; c++) I[i * 3 + c] = map[idx[t * 3 + c]]; M[i] = m16[t]; });
        put(g ? `${n.name} ${cuts[g - 1].name}` : n.name, P, N, U, C, I, M);
      }
    }
    tris += nt;
  }
  const bySlot = new Map(used.map((i) => [slotOf(i), mats.get(i)]));
  return { meshes, materials: bySlot, tris };
}

/** Glass with vertex colours: one material per colour of pane (the colour of each triangle's first corner), and the vertices made white. */
function paneMaterials(part, mn, glass, p, m16, t0, col, v0) {
  const s = store(part), base = part.json.materials[mn];
  for (let t = 0; t < p.idx.length / 3; t++) {
    const v = p.idx[t * 3], key = `${mn}:${p.col.subarray(v * 4, v * 4 + 4).join(',')}`;
    if (!s.panes.has(key)) {
      const c = [0, 1, 2].map((k) => toLinear(p.col[v * 4 + k] / 255)), a = (p.col[v * 4 + 3] / 255) * glass.alpha;
      s.panes.set(key, part.material({ ...base, name: `${base.name} ${s.panes.size}`, base: through(c.map((x, k) => x * glass.flat[k]), a) }));
    }
    m16[t0 + t] = s.panes.get(key);
  }
  col.fill(255, v0 * 4, (v0 + p.pos.length / 3) * 4);
}

/** glb_pictures.py's answers by the job asked (its JSON) */
const PICTURES = new Map();
/** Materials for the glTF materials `list` ([{ i, slot }]); returns Map(glTF index -> part material number). Shared within a part by slot and source. */
function materials(part, glb, list, opts) {
  const s = store(part), out = new Map(), jobs = [], todo = [];
  const texDir = opts.tex ?? dirname(glb.file), cache = CACHE;
  mkdirSync(cache, { recursive: true });
  for (const { i, slot } of list) {
    const d = opts.materials?.[slot], gm = i >= 0 ? glb.json.materials[i] : {};
    const key = `${d ? `manifest:${texDir}:${slot}` : `glb:${glb.file}:${i}`}:${opts.tag ?? ''}`;
    if (s.materials.has(key)) { out.set(i, s.materials.get(key)); continue; }
    const t = d ? fromManifest(d, texDir) : fromGltf(glb, gm, cache);
    jobs.push({ color: t.color, normal: t.normal, orm: t.orm, cache, sources: opts.sources ?? SOURCES });
    todo.push({ i, slot, d, gm, key, t });
  }
  if (jobs.length) {
    // the pictures of each material are found once a process (a run of many tiles asks for the same ones again and again)
    const keys = jobs.map((j) => JSON.stringify(j)), ask = [...new Set(keys.filter((k) => !PICTURES.has(k)))];
    const t0 = Date.now();
    if (ask.length) JSON.parse(execFileSync(PYTHON, ["-I", join(HERE, "glb_pictures.py")], { input: `[${ask.join(',')}]`, maxBuffer: 1 << 26 }).toString()).forEach((r, k) => PICTURES.set(ask[k], r));
    const got = keys.map((k) => PICTURES.get(k));
    if (process.env.SF_DEBUG) console.log(`pictures for ${jobs.length} materials (${ask.length} new): ${Date.now() - t0} ms`);
    todo.forEach((w, k) => {
      const m = describe(part, w, got[k]);
      const done = opts.override ? opts.override(w.slot, m, w.gm) ?? m : m;
      const same = JSON.stringify(done), n = s.same.get(same) ?? part.material(done);
      s.same.set(same, n);
      if (done.flags?.includes('glass')) s.glass.set(n, { alpha: w.t.alpha ?? 1, flat: w.t.flat ?? [1, 1, 1] });
      s.materials.set(w.key, n);
      out.set(w.i, n);
    });
  }
  return out;
}

function fromManifest(d, texDir) {
  const pic = (v) => (typeof v === 'string' && !v.startsWith('#') ? join(texDir, v) : null);
  return {
    color: pic(d.color), normal: pic(d.normal), orm: pic(d.orm), flat: typeof d.color === 'string' && d.color.startsWith('#') ? hex(d.color) : null,
    alpha: d.alpha, cutoff: d.cutoff, rough: d.roughness, metal: d.metallic, emissive: typeof d.emissive === 'string' ? hex(d.emissive) : null, through: d.translucency?.k,
  };
}

function fromGltf(glb, gm, cache) {
  const pbr = gm.pbrMetallicRoughness ?? {}, ext = gm.extensions ?? {};
  const pic = (t) => {
    if (!t) return null;
    const tex = glb.json.textures[t.index], src = tex.extensions?.EXT_texture_webp?.source ?? tex.source;
    if (src === undefined) { console.warn(`${glb.file}: a picture of ${gm.name} is KTX2 or missing and is left out`); return null; }
    const im = glb.image(src);
    if (im.ext === '.ktx2') { console.warn(`${glb.file}: ${gm.name}: KTX2 is not read`); return null; }
    if (t.extensions?.KHR_texture_transform) console.warn(`${glb.file}: ${gm.name}: KHR_texture_transform is ignored`);
    const h = createHash('sha1').update(im.bytes).digest('hex').slice(0, 16);
    const f = join(cache, `${(im.name ?? 'img').replace(/[^\w.-]/g, '_').replace(/\.(png|webp|jpe?g)$/i, '')}.${h}${im.ext}`);
    if (!existsSync(f)) writeFileSync(f, im.bytes);
    return f;
  };
  const f = pbr.baseColorFactor ?? [1, 1, 1, 1], color = pic(pbr.baseColorTexture);
  const e = gm.emissiveFactor ?? [0, 0, 0], strength = ext.KHR_materials_emissive_strength?.emissiveStrength ?? 1;
  return {
    color, normal: pic(gm.normalTexture), orm: pic(pbr.metallicRoughnessTexture), emissivePic: pic(gm.emissiveTexture),
    flat: color ? null : f.slice(0, 3), tint: color ? f.slice(0, 3) : null,
    alpha: gm.alphaMode === 'BLEND' && !color ? f[3] : undefined, blend: gm.alphaMode === 'BLEND', cutoff: gm.alphaMode === 'MASK' ? gm.alphaCutoff ?? 0.5 : undefined,
    rough: pbr.roughnessFactor ?? 1, metal: pbr.metallicFactor ?? 1, emissive: e.some((x) => x > 0) ? e.map((x) => x * strength) : null,
    through: ext.KHR_materials_diffuse_transmission?.diffuseTransmissionFactor, glass: (ext.KHR_materials_transmission?.transmissionFactor ?? 0) > 0,
    gltf: true,
  };
}

/** One material of the contract from what was found. */
/** What comes through a pane of colour `c` (linear) painted over with opacity `a` by the old renderer: clear where it was clear, its hue where tinted. */
const through = (c, a) => {
  const top = Math.max(...c), hue = top > 0.02 ? c.map((v) => (v / top) * 0.9) : c;
  return round(hue.map((v) => Math.min(1 - a + a * v, 1)));
};

function describe(part, w, got) {
  const { slot, t } = w;
  const m = { name: slot, flags: [] };
  if (got.color) m.color = picture(part, got.color, '');
  if (got.detail) m.detail = picture(part, got.detail, 'detail');            // named after the picture, not after whichever slot asked first: the same in every part
  const leaves = /^leaves_|^leaf/.test(slot) || t.through !== undefined;
  if (t.cutoff !== undefined || (t.blend && got.alpha)) m.flags.push('cutout');
  if (leaves) { m.flags.push('thin'); m.p = [Math.min(Math.max(t.through ?? 0.4, 0.3), 0.5), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]; }
  if (t.flat) m.base = round(reflectance(t.flat));
  else if (t.tint) m.base = round(t.tint);
  if ((t.alpha !== undefined && !got.color) || t.glass) {
    m.flags.push('glass');
    m.base = through(t.flat ?? [1, 1, 1], t.alpha ?? 0);
  }
  // with a detail picture, rough and metal multiply its channels; without one they are the numbers
  m.rough = got.detail && t.orm ? (t.gltf ? t.rough : 1) : t.rough ?? (t.orm ? 1 : 0.6);
  m.metal = got.detail && t.orm ? (t.gltf ? t.metal : 1) : t.metal ?? 0;
  if (t.emissive && !FAKE_GLOW.has(slot)) {
    const nits = NITS[slot] ?? 300;
    m.emit = round(t.emissive.map((v) => v * nits), 2);
    if (t.emissivePic) m.emissive = picture(part, t.emissivePic, 'glow');
  }
  m.from = { color: got.from.color, normal: got.from.normal, orm: got.from.orm };
  return m;
}

// node engine/export/glb.mjs <file.glb> [part] [manifest folder]: one GLB as a part of its own, each mesh once at the origin, to look at with the tools.
if (process.argv[1] && new URL(import.meta.url).pathname === process.argv[1]) {
  const [file, name = 'glbtest', dir] = process.argv.slice(2);
  if (!file) { console.log('usage: node engine/export/glb.mjs <file.glb> [part] [manifest folder]'); process.exit(1); }
  const { Part } = await import('./part.mjs');
  const man = dir ? readManifest(dir) : existsSync(join(dirname(file), 'manifest.json')) ? readManifest(dirname(file)) : null;
  const part = new Part(name), r = await addGlb(part, file, { materials: man?.materials });
  for (const m of r.meshes.values()) part.instance(m);
  part.done();
}
