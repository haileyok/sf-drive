/** Puts the WGSL together: what is shared, the two ways through the trees, the surface programs and the choice between them. */
import lib from "../wgsl/lib.wgsl?raw";
import rays from "../wgsl/rays.wgsl?raw";
import hit from "../wgsl/hit.wgsl?raw";
import light from "../wgsl/light.wgsl?raw";
import hair from "../wgsl/hair.wgsl?raw";

const files = import.meta.glob("../wgsl/surfaces/*.wgsl", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
export const surfaces = new Map(Object.entries(files).map(([k, v]) => [k.replace(/^.*\/|\.wgsl$/g, ""), v]));

export function shared(families: string[]): string {
  const at = rays.indexOf("fn NAME("), twin = (name: string, shadow: boolean) => rays.slice(at).replaceAll("NAME", name).replaceAll("SHADOW", String(shadow));
  const used = families.map((f, i) => ({ f, i })).filter(({ f }) => f !== "pbr" && surfaces.has(f));
  return [lib, rays.slice(0, at), twin("closest", false), twin("shadow", true), hit, ...used.map(({ f }) => surfaces.get(f)!),
    `fn surface_any(h: Hit, m: Material) -> Surface { switch m.family { ${used.map(({ f, i }) => `case ${i}u: { return surface_${f}(h, m); }`).join(" ")} default: { return surface_pbr(h, m); } } }\nfn surface(h: Hit, m: Material) -> Surface { var s = surface_any(h, m); if (any(s.emit > vec3f(0.0)) && !burns(m, h.x)) { s.emit = vec3f(0.0); } return s; }`, hair, light].join("\n");
}
