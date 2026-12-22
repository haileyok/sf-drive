/** Lamps as numbers, for the tools and the page alike. */
export interface LightJson { kind: "point" | "spot" | "rect"; pos: number[]; dir?: number[]; radius?: number; size?: number[]; right?: number[]; angle?: number[]; lumens: number; color?: number[]; kelvin?: number; when?: string | number[]; why?: string; /** in a room, behind glass */ inside?: boolean }
/** Numbers of one lamp: the 16 the programs read (wgsl/light.wgsl), then when it burns (from, to; -1, -1: at night; 0, 0: always), whether it hangs in a room, how strong it is. */
export const LAMP = 20;
/** Colour of a glowing body, brightest channel 1 (fit by Tanner Helland, made linear). */
export function kelvin(k: number): number[] {
  const t = k / 100, c = (v: number) => Math.min(255, Math.max(0, v)) / 255;
  const r = t <= 66 ? 1 : c(329.7 * (t - 60) ** -0.1332), g = t <= 66 ? c(99.47 * Math.log(t) - 161.1) : c(288.1 * (t - 60) ** -0.0755), b = t >= 66 ? 1 : t <= 19 ? 0 : c(138.5 * Math.log(t - 10) - 305);
  return [r, g, b].map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
}
export function lampNumbers(l: LightJson, f: Float32Array, o: number) {
  const col = l.color ?? kelvin(l.kelvin ?? 3000), sum = 0.2126 * col[0] + 0.7152 * col[1] + 0.0722 * col[2], kind = l.kind === "rect" ? 2 : l.kind === "spot" ? 1 : 0, d = l.dir ?? [0, -1, 0], dl = Math.hypot(d[0], d[1], d[2]) || 1;
  const [a0, a1] = (l.angle ?? [30, 60]).map((a) => Math.cos((a * Math.PI) / 180)); let k: number;
  if (kind === 2) k = l.lumens / (Math.PI * l.size![0] * l.size![1]); else if (kind === 1) k = l.lumens / (2 * Math.PI * (1 - (a0 + a1) / 2)); else k = l.lumens / (4 * Math.PI);
  f.set([l.pos[0], l.pos[1], l.pos[2], kind, d[0] / dl, d[1] / dl, d[2] / dl, Math.max(l.radius ?? 0.05, 0.01), (col[0] / sum) * k, (col[1] / sum) * k, (col[2] / sum) * k, a0], o);
  if (kind === 2) { const r = l.right ?? [1, 0, 0], rl = Math.hypot(r[0], r[1], r[2]) || 1, hw = l.size![0] / 2; f.set([(r[0] / rl) * hw, (r[1] / rl) * hw, (r[2] / rl) * hw, l.size![1] / 2], o + 12); } else f[o + 15] = a1;
  const w = l.when === "night" ? [-1, -1] : Array.isArray(l.when) ? l.when : [0, 0]; f[o + 16] = w[0]; f[o + 17] = w[1]; f[o + 18] = l.inside ?? /^(flat|hotel room|office|shop|room|pendant|ceiling|table_lamp)/.test(l.why ?? "") ? 1 : 0; f[o + 19] = kind === 2 ? k * l.size![0] * l.size![1] : k;
}
