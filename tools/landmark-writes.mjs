// landmark-writes.mjs <base url> name,name [extra query]: what of the landmarks is written to the card after it was drawn from, in landmark-dev.html on the processor (dear on a Mac, docs/WORKING.md).
// The game's clock goes on in the middle, for the hands of the towers.
import { chromium } from "playwright-core";
const [url, names, extra = ""] = process.argv.slice(2);
const b = await chromium.launch({ channel: "chromium", headless: true, args: ["--use-angle=swiftshader", "--use-gl=angle", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] });
for (const n of names.split(",")) {
  const p = await b.newPage({ viewport: { width: 320, height: 200 } });
  p.on("pageerror", (e) => console.log(n, "[pageerror]", String(e.stack ?? e).slice(0, 300)));
  await p.addInitScript(() => {
    const G = WebGL2RenderingContext.prototype, M = (window.__writes = { late: {}, parts: {}, list: 0, total: 0, sent: 0, waits: 0 }), B = new WeakMap(), T = new WeakMap(), V = new WeakMap(), bound = {}, units = {};
    let vao = null, unit = 33984, gl = null;
    const wrap = (k, f) => { const o = G[k]; G[k] = function (...a) { gl = this; f.call(this, a); return o.apply(this, a); }; };
    const who = () => (new Error().stack ?? "").split("\n").slice(3).map((l) => l.match(/at (?:Object\.|async |new )?([\w.$<>]+)/)?.[1]).filter((x) => x && !/^(G\.|who|note|wrap)/.test(x)).slice(0, 4).join(" < ");
    const note = (box, k, bytes) => { const r = (box[k] ??= [0, 0]); r[0]++; r[1] += bytes; };
    const at = (m, k, d) => { let i = m.get(k); if (!i) m.set(k, (i = d())); return i; }, buf = (x) => at(B, x, () => ({ size: 0, index: false, drawn: false })), arr = () => at(V, vao ?? M, () => ({ index: null, attributes: new Set() }));
    wrap("activeTexture", ([u]) => { unit = u; });
    wrap("bindVertexArray", ([v]) => { vao = v; });
    wrap("bindTexture", ([t, x]) => { (units[unit] ??= {})[t] = x; });
    wrap("bindBuffer", ([t, x]) => { bound[t] = x; if (t === 34963) { arr().index = x; if (x) buf(x).index = true; } });
    wrap("vertexAttribPointer", () => { if (bound[34962]) arr().attributes.add(bound[34962]); });
    wrap("bufferData", ([t, d]) => { const x = bound[t]; if (!x || t === 35345) return; const i = buf(x); i.size = typeof d === "number" ? d : d?.byteLength ?? 0; i.drawn = false; M.sent += i.size; M.total++; if (i.index) M.list = Math.max(M.list, i.size / (d?.BYTES_PER_ELEMENT ?? 4)); });
    wrap("bufferSubData", ([t, , d]) => { const x = bound[t]; if (!x || t === 35345) return; const i = buf(x); note(i.drawn ? M.late : M.parts, `${i.index ? "INDEX" : "vertex"} buffer of ${i.size} bytes: ${who()}`, d.byteLength); });
    const pic = (x) => at(T, x, () => ({ drawn: false }));
    for (const [k, target] of [["texImage2D", 0], ["texSubImage2D", 0], ["texSubImage3D", 0], ["texImage3D", 0], ["compressedTexSubImage3D", 0], ["compressedTexSubImage2D", 0], ["copyTexSubImage3D", 0], ["generateMipmap", 0]])
      wrap(k, (a) => { const x = units[unit]?.[a[target] >= 34069 && a[target] <= 34074 ? 34067 : a[target]]; if (x && pic(x).drawn) note(M.late, `texture, ${k}: ${who()}`, 0); });
    let program = null; const P = new WeakMap(), kinds = new Map([[35678, 3553], [35682, 3553], [36289, 35866], [36292, 35866], [35680, 34067], [35679, 32879]]);
    wrap("useProgram", ([x]) => { program = x; });
    for (const k of ["uniform1i", "uniform1iv"]) wrap(k, () => { if (program) P.delete(program); });
    const reads = () => {                       // [unit, target] of the pictures the program looks at
      if (!program) return [];
      let r = P.get(program); if (r) return r;
      P.set(program, (r = []));
      for (let i = 0, n = gl.getProgramParameter(program, 35718); i < n; i++) {
        const u = gl.getActiveUniform(program, i), t = kinds.get(u.type); if (!t) continue;
        for (let k = 0; k < u.size; k++) { const l = gl.getUniformLocation(program, u.name.replace("[0]", `[${k}]`)); if (l) r.push([gl.getUniform(program, l), t]); }
      }
      return r;
    };
    const drawn = () => { const v = arr(); if (v.index) buf(v.index).drawn = true; for (const x of v.attributes) buf(x).drawn = true; for (const [u, t] of reads()) { const x = units[33984 + u]?.[t]; if (x) pic(x).drawn = true; } };
    for (const k of ["drawElements", "drawElementsInstanced", "drawArrays", "drawArraysInstanced"]) wrap(k, drawn);
  });
  await p.goto(`${url}landmark-dev.html?name=${n}&eye=0,20,60&at=0,10,0${extra}`);
  await p.waitForFunction(() => window.__done > 3, null, { timeout: 240000, polling: 200 });
  const before = await p.evaluate(async () => { const s = JSON.stringify(window.__writes.late); for (let i = 1; i < 6; i++) { window.__env.hours += 0.01; await new Promise((r) => setTimeout(r, 400)); } return s; });
  const r = await p.evaluate(() => window.__writes);
  console.log(`${n}: ${r.total} buffers, ${(r.sent / 1e6).toFixed(1)} MB, longest index list ${r.list}`);
  console.log("  written after a draw, while loading:", before);
  console.log("  after five steps of the clock:", JSON.stringify(r.late));
  console.log("  in parts before the first draw:", JSON.stringify(r.parts));
  await p.close();
}
await b.close();
