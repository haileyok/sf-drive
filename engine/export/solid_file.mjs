/**
 * The collision map's file (engine/src/solid.ts reads it; the format is described there): SOL2, small numbers in place of floats, for coupe_solid.mjs,
 * coupe_moves.mjs and coupe_walk.mjs. A map in memory is { circles: Float32Array (x, z, r, lo, hi), boxes: Float32Array (x, z, half along, half across, cos,
 * sin, lo, hi), polys: Uint32Array and polyH: Float32Array over the same words (first corner, corners, lo, hi), corners: Float32Array (x, z), x0, z0, cell, nx,
 * nz, start: Uint32Array (nx * nz + 1), list: Uint32Array, heavyCircles, heavyBoxes }: the circles and boxes from heavyCircles, heavyBoxes on are light.
 * decode() reads SOL1 too (all heavy).
 */

const SOL1 = 0x314c4f53, SOL2 = 0x324c4f53;

/** the map's bytes -> a map */
export function decode(bytes) {
  const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length), u = new Uint32Array(buf, 0, Math.min(13, bytes.length >> 2)), f = new Float32Array(buf, 0, u.length);
  const nc = u[1], nb = u[2], np = u[3], nv = u[4], x0 = f[5], z0 = f[6], cell = f[7], nx = u[8], nz = u[9];
  if (u[0] === SOL1) {
    let at = 40;
    const circles = new Float32Array(buf, at, nc * 5); at += nc * 20;
    const boxes = new Float32Array(buf, at, nb * 8); at += nb * 32;
    const polys = new Uint32Array(buf, at, np * 4), polyH = new Float32Array(buf, at, np * 4); at += np * 16;
    const corners = new Float32Array(buf, at, nv * 2); at += nv * 8;
    const start = new Uint32Array(buf, at, nx * nz + 1); at += (nx * nz + 1) * 4;
    return { circles, boxes, polys, polyH, corners, x0, z0, cell, nx, nz, start, list: new Uint32Array(buf, at, start[nx * nz]), heavyCircles: nc, heavyBoxes: nb };
  }
  if (u[0] !== SOL2) throw new Error('not a collision map');
  const step = f[12];
  let at = 52;
  const take = (n, T = Int16Array) => { const a = new T(buf, at, n); at += (n * 2 + 3) & ~3; return a; };
  const circles = new Float32Array(nc * 5), boxes = new Float32Array(nb * 8), polys = new Uint32Array(np * 4), polyH = new Float32Array(polys.buffer), corners = new Float32Array(nv * 2);
  { const x = take(nc), z = take(nc), r = take(nc, Uint16Array), lo = take(nc), hi = take(nc); for (let n = 0; n < nc; n++) circles.set([x[n] * step, z[n] * step, r[n] / 1000, lo[n] / 100, hi[n] / 100], n * 5); }
  {
    const x = take(nb), z = take(nb), hl = take(nb, Uint16Array), hw = take(nb, Uint16Array), h = take(nb, Uint16Array), lo = take(nb), hi = take(nb);
    for (let n = 0; n < nb; n++) { const a = (h[n] / 65536) * 2 * Math.PI; boxes.set([x[n] * step, z[n] * step, hl[n] / 1000, hw[n] / 1000, Math.cos(a), Math.sin(a), lo[n] / 100, hi[n] / 100], n * 8); }
  }
  { const k = take(np, Uint16Array), lo = take(np), hi = take(np); let first = 0; for (let n = 0; n < np; n++) { polys[n * 4] = first; polys[n * 4 + 1] = k[n]; polyH[n * 4 + 2] = lo[n] / 100; polyH[n * 4 + 3] = hi[n] / 100; first += k[n]; } }
  { const dx = take(nv, Uint16Array), dz = take(nv, Uint16Array); let x = 0, z = 0; for (let k = 0; k < nv; k++) { x = (x + dx[k]) & 0xffff; z = (z + dz[k]) & 0xffff; corners[k * 2] = ((x << 16) >> 16) * step; corners[k * 2 + 1] = ((z << 16) >> 16) * step; } }
  const cells = nx * nz, count = take(cells, Uint16Array), start = new Uint32Array(cells + 1);
  for (let c = 0; c < cells; c++) start[c + 1] = start[c] + count[c];
  const m = start[cells], lo = take(m, Uint16Array), hi = take(m, Uint16Array), list = new Uint32Array(m);
  for (let c = 0; c < cells; c++) { let e = 0; for (let j = start[c]; j < start[c + 1]; j++) { e = (e + (lo[j] | (hi[j] << 16))) >>> 0; list[j] = e; } }
  return { circles, boxes, polys, polyH, corners, x0, z0, cell, nx, nz, start, list, heavyCircles: u[10], heavyBoxes: u[11], step };
}

/** the step of positions for a map whose farthest x or z is `far` m from the scene's origin: 2 cm, or a little more if it reaches further than 640 m */
export const stepFor = (far) => Math.max(0.02, Math.ceil((far / 32000) * 1000) / 1000);
/** the step of a map's shapes: circles and boxes as lists of numbers (x, z first), corners as x, z, x, z ... */
export function stepOf(circles, boxes, corners) {
  let far = 0;
  for (const c of circles) far = Math.max(far, Math.abs(c[0]), Math.abs(c[1]));
  for (const b of boxes) far = Math.max(far, Math.abs(b[0]), Math.abs(b[1]));
  for (const v of corners) far = Math.max(far, Math.abs(v));
  return stepFor(far);
}
/** Shapes as the file will give them back (in place): circle [x, z, r, lo, hi], box [x, z, hl, hw, cos, sin, lo, hi], corners; so that checks on them hold for the file. */
export function round(circles, boxes, corners, step) {
  const q = (v) => Math.round(v / step) * step, cm = (v) => Math.max(-32768, Math.min(32767, Math.round(v * 100))) / 100, mm = (v) => Math.max(0, Math.min(65535, Math.round(v * 1000))) / 1000;
  for (const c of circles) { c[0] = q(c[0]); c[1] = q(c[1]); c[2] = mm(c[2]); c[3] = cm(c[3]); c[4] = cm(c[4]); }
  for (const b of boxes) {
    const a = ((Math.round((Math.atan2(b[5], b[4]) / (2 * Math.PI)) * 65536) & 0xffff) / 65536) * 2 * Math.PI;
    b[0] = q(b[0]); b[1] = q(b[1]); b[2] = mm(b[2]); b[3] = mm(b[3]); b[4] = Math.cos(a); b[5] = Math.sin(a); b[6] = cm(b[6]); b[7] = cm(b[7]);
  }
  for (let k = 0; k < corners.length; k++) corners[k] = q(corners[k]);
}

/** a map -> its bytes (SOL2); positions to whole steps (stepFor) */
export function encode(m) {
  const nc = m.circles.length / 5, nb = m.boxes.length / 8, np = m.polys.length / 4, nv = m.corners.length / 2, cells = m.nx * m.nz, nl = m.start[cells];
  let far = 0;
  for (let k = 0; k < nc; k++) far = Math.max(far, Math.abs(m.circles[k * 5]), Math.abs(m.circles[k * 5 + 1]));
  for (let k = 0; k < nb; k++) far = Math.max(far, Math.abs(m.boxes[k * 8]), Math.abs(m.boxes[k * 8 + 1]));
  for (let k = 0; k < nv * 2; k++) far = Math.max(far, Math.abs(m.corners[k]));
  const step = m.step ?? stepFor(far);
  const parts = [];
  const head = new ArrayBuffer(52), U = new Uint32Array(head), F = new Float32Array(head);
  U[0] = SOL2; U[1] = nc; U[2] = nb; U[3] = np; U[4] = nv; F[5] = m.x0; F[6] = m.z0; F[7] = m.cell; U[8] = m.nx; U[9] = m.nz; U[10] = m.heavyCircles; U[11] = m.heavyBoxes; F[12] = step;
  parts.push(new Uint8Array(head));
  const put = (n, T, fill) => { const a = new T((n + 1) & ~1); for (let k = 0; k < n; k++) a[k] = fill(k); parts.push(new Uint8Array(a.buffer)); };
  const q = (v) => Math.round(v / step), cm = (v) => Math.max(-32768, Math.min(32767, Math.round(v * 100))), mm = (v) => Math.max(0, Math.min(65535, Math.round(v * 1000)));
  const C = m.circles, B = m.boxes;
  put(nc, Int16Array, (n) => q(C[n * 5])); put(nc, Int16Array, (n) => q(C[n * 5 + 1])); put(nc, Uint16Array, (n) => mm(C[n * 5 + 2])); put(nc, Int16Array, (n) => cm(C[n * 5 + 3])); put(nc, Int16Array, (n) => cm(C[n * 5 + 4]));
  put(nb, Int16Array, (n) => q(B[n * 8])); put(nb, Int16Array, (n) => q(B[n * 8 + 1])); put(nb, Uint16Array, (n) => mm(B[n * 8 + 2])); put(nb, Uint16Array, (n) => mm(B[n * 8 + 3]));
  put(nb, Uint16Array, (n) => Math.round((Math.atan2(B[n * 8 + 5], B[n * 8 + 4]) / (2 * Math.PI)) * 65536) & 0xffff); put(nb, Int16Array, (n) => cm(B[n * 8 + 6])); put(nb, Int16Array, (n) => cm(B[n * 8 + 7]));
  // outlines: each one's corners follow the last one's (as polys come in order; a clipped map renumbers them so)
  let first = 0;
  for (let n = 0; n < np; n++) { if (m.polys[n * 4] !== first) throw new Error('outlines out of order'); first += m.polys[n * 4 + 1]; }
  put(np, Uint16Array, (n) => m.polys[n * 4 + 1]); put(np, Int16Array, (n) => cm(m.polyH[n * 4 + 2])); put(np, Int16Array, (n) => cm(m.polyH[n * 4 + 3]));
  const V = m.corners;
  put(nv, Uint16Array, (k) => (q(V[k * 2]) - (k ? q(V[k * 2 - 2]) : 0)) & 0xffff); put(nv, Uint16Array, (k) => (q(V[k * 2 + 1]) - (k ? q(V[k * 2 - 1]) : 0)) & 0xffff);
  // cells: how many in each, then the list, rising within each cell, each as its difference from the one before
  const d = new Uint32Array(nl);
  for (let c = 0; c < cells; c++) { const a = Array.from(m.list.subarray(m.start[c], m.start[c + 1])).sort((p, r) => p - r); let prev = 0; a.forEach((e, j) => { d[m.start[c] + j] = e - prev; prev = e; }); }
  put(cells, Uint16Array, (c) => { const k = m.start[c + 1] - m.start[c]; if (k > 65535) throw new Error('too much in one cell'); return k; });
  put(nl, Uint16Array, (j) => d[j] & 0xffff); put(nl, Uint16Array, (j) => d[j] >>> 16);
  return Buffer.concat(parts);
}
