/** Puts the WGSL together: what is shared, the two ways through the trees, the surface programs and the choice between them. */
import lib from "../wgsl/lib.wgsl?raw";
import rays from "../wgsl/rays.wgsl?raw";
import hit from "../wgsl/hit.wgsl?raw";
import light from "../wgsl/light.wgsl?raw";
import hair from "../wgsl/hair.wgsl?raw";

const files = import.meta.glob("../wgsl/surfaces/*.wgsl", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
export const surfaces = new Map(Object.entries(files).map(([k, v]) => [k.replace(/^.*\/|\.wgsl$/g, ""), v]));

/** `simple`: whatever has a program of its own is only its colour on the whole. Compiles in a fifth of the time: what follows rays begins with this and gets the whole one when that is ready (src/live.ts). */
export function shared(families: string[], simple = false, only: (family: string) => boolean = () => true): string {
  const at = rays.indexOf("fn NAME("), twin = (name: string, shadow: boolean) => rays.slice(at).replaceAll("NAME", name).replaceAll("SHADOW", String(shadow));
  const used = families.map((f, i) => ({ f, i })).filter(({ f }) => f !== "pbr" && surfaces.has(f) && (f === "hair" || (!simple && only(f)))); const ground = families.indexOf("ground"), plain = `
/** The simple program needs no pictures itself, but nobody else says which ones the finished picture does (wgsl/fill.wgsl can't): without this the walls stayed bare until the whole program was there, 20 s and more. */
fn ask_for(h: Hit, m: Material) {
  if (!telling) { return; } let g = m.family == ${ground < 0 ? 0xffffffff : ground}u; let k = select(1.0, 1.0 / max(m.p[1], 0.01), g); let dx = h.ddx * k; let dy = h.ddy * k; var c = vec4f(0.0);
  if (m.color != NONE) { c += tex_color(m.color, h.uv * k, dx, dy); } if (m.detail != NONE) { c += tex_detail(m.detail, h.uv * k, dx, dy); }
  if (g) { for (var i = 3u; i < 7u; i += 3u) { if (m.p[i] >= 0.0) { let n = u32(m.p[i]); let q = 1.0 / max(m.p[i + 1u], 0.01); c += tex_color(texref(m, n), h.uv * q, h.ddx * q, h.ddy * q) + tex_detail(texref(m, n + 1u), h.uv * q, h.ddx * q, h.ddy * q); } } }
  asked_ = c.x;
}
var<private> asked_: f32;
fn surface_mean(h: Hit, m: Material) -> Surface { ask_for(h, m); let w = words[env.at0.y + m.id * 8u + 4u].w; if (w == 0u) { return default_surface(h); } let c = unpack4x8unorm(w); var s = surface_of(c.rgb * c.rgb * h.col.rgb, h.ns, clamp(m.rough, 0.2, 1.0)); s.through = select(s.base * c.w, m.base, (m.flags & GLASS) != 0u); s.emit = m.emit; return s; }\n`;
  return [lib, rays.slice(0, at), twin("closest", false), twin("shadow", true), hit, ...used.map(({ f }) => surfaces.get(f)!),
    `${simple ? plain : ""}fn surface_any(h: Hit, m: Material) -> Surface { switch m.family { ${used.map(({ f, i }) => `case ${i}u: { return surface_${f}(h, m); }`).join(" ")} ${simple ? "case 0u: { return surface_pbr(h, m); } default: { return surface_mean(h, m); }" : "default: { return surface_pbr(h, m); }"} } }\nfn surface(h: Hit, m: Material) -> Surface { var s = surface_any(h, m); if (any(s.emit > vec3f(0.0)) && !burns(m, h.x)) { s.emit = vec3f(0.0); } return s; }`, hair, light].join("\n");
}
