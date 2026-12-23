import { L } from "./layers";
import type { Mat } from "./sink";
import type { Building, Style } from "./types";

/** Integer hash to 0..1; every decision about a building comes from its seed and a fixed key, never from call order. */
export function rnd(seed: number, key: number): number {
  let h = Math.imul(seed ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(key + 0x7f4a7c15, 0xc2b2ae35);
  h ^= h >>> 15; h = Math.imul(h, 0x2c1b3c6d); h ^= h >>> 12; h = Math.imul(h, 0x297a2d39); h ^= h >>> 15;
  return (h >>> 0) / 4294967296;
}
export const pick = <T>(a: readonly T[], r: number): T => a[Math.min(a.length - 1, Math.floor(r * a.length))];
type RGB = readonly [number, number, number];
const hex = (s: string): RGB => [parseInt(s.slice(0, 2), 16), parseInt(s.slice(2, 4), 16), parseInt(s.slice(4, 6), 16)];
const list = (s: string): RGB[] => s.trim().split(/\s+/).map(hex);

/** Paint schemes as house painters in San Francisco use them: body, trim, accent. */
const VICTORIAN = `
d9cfb4 f1ece0 7b3f35|c7cfd2 f4f2ec 3f5568|9fb3b8 f3efe4 7a4a3a|e6d9b8 fbf7ec 5d6f58|b9c4ae f2eee0 6b3b34|6f8a94 efece4 b08d4a
40566b eae6da b8923f|51655a ece6d4 a1552f|d8b9a2 f5efe4 6d4a45|cfc3cf f5f2f0 5a4a68|e8dfd0 ffffff 8b7d6b|a9a89f f3f1ea 2f3a44
8b9aa5 f6f4ee 33465a|dcc58c f7f1df 5b6b45|b7a48a f3ecdc 5a2e2a|efe6d2 faf8f0 a8743a|7d7f80 f0efeb 1f2a33|c4a7a0 f4ece6 5d3a44
92a890 f0ebdd 7b5a3a|e3cdb0 f8f3e8 446274|5c6b7d e9e4d8 a3483c|cbd5c5 ffffff 5d7a6e|f0e7d6 ffffff b5a07a|3d4a50 dcd6c8 a87f3d|d2d6d8 ffffff 6a7680
e0d2be f8f4ea 7a5a48|bccbd6 f7f5ef 53708a|a7887a f1e9dd 3f3a3a|f3efe6 ffffff c2b8a3|b48f6c f2e9da 4d3a2c
6b2f3a f0e6d2 c9a24b|2f4f4a efe6cf b5533c|3b4a6b f2ead8 c7a04a|8c5a2e f3e7cd 4a2b22|c98f3c f6ead0 6a2f28|7c8f5a f1ead6 5c2e2e|a65a45 f3e6d3 2f4540
5f4b66 eee6ea c2a35a|4f7f86 f4efe0 d08a4a|d98c74 fbf2e6 5a6f73|6fa3a0 f8f3e6 a34a3f|e7c65a fffaea 4f6a80|b5c9dc ffffff 2e4b74|e9b9b5 fdf4ee 8a4a55
f2ead9 6f8573 a5522f|e6dcc6 7a3d33 3d5a55|dfe3e0 4c6272 b08a45|efe7d8 b59a6a 5a3a2c|c4d0c0 3f5a4c 9a4a35|d9c3a5 5a3d30 b88a3e
3f4346 3f4346 d0a03a|565a5c 4a4e50 b5532e|2b2e31 2b2e31 a86a3c|8a8d8c 74777a 26292b|23303f 23303f c5a15a|f4f2ee f4f2ee 2a2d30`.trim().split(/[|\n]/).map(list);
const STUCCO = `
e9dfca f6f1e6 8a5a40|efe8da ffffff a08c74|dccbb0 f4ecdc 7a4b35|e7cfb5 f8f0e2 6e4a3a|d8d3c7 f4f2ec 6b655c|c9b799 efe7d6 5b4636|e4d6c8 faf5ee 8d6b5a
cfd3cd f3f3ee 5c6660|e6c9b8 f8efe7 84513f|d5dcd9 f7f8f5 55696b|f2ead2 ffffff b18a4c|b9b2a6 ece8e0 443f3a|dfe0dc ffffff 7c7c78|c7a98c f0e6d8 54392b
e8e2cf fdfbf4 5f7a6a|bcc6cb f2f3f1 4b5d68|eedfc0 fff9ea a35f3b|a8aca6 eceae3 38403f
efe6d2 4f5f50 7a4b35|e8d8bd 6b4634 8a5a40|dfe0dc 45525c 45525c|f1ece0 8a8f8c 3b3f42|cdbfa5 f2ecdf 3e5a52|f0c9a8 fff5e6 5c7a74|bcd3c6 ffffff 4c6a5c
f3dfa0 fffbe8 8a5a40|c9d6e3 ffffff 4c5f78|e8b9a0 fff3e8 7a4a3f|5c6468 f0efeb b8743a`.trim().split(/[|\n]/).map(list);
const MODERN = `
f0efec d8d7d3 3a3c3e|dcdad4 f2f1ee 2c2e30|8d9194 e3e3e0 25282b|3c4144 c9c9c6 1e2022|c9c2b5 f0ede6 3a3632|e8e4da ffffff 9a5a34|54605f dddcd6 23282a
b7bcbd efefed 2f4a5c|efece4 ffffff 5a6b58|7a6a5c e6e0d6 2a2623|a04f37 e9e4da 2b2b2c|d3cfc6 f4f2ed 4b4f52`.trim().split(/[|\n]/).map(list);
/** Render of the large apartment houses: cream, buff, sand, greys. */
const MASONRY = `
ddd2ba efe9da 6e5a46|d3c4a4 ece3cf 5d4a3a|cfcabd ebe8df 4c4f50|e4dcca f5f1e6 7a6148|c2b8a4 e8e1d0 54453a|b9b8b1 e6e5df 3f4447|d9c7ab f0e6d2 6b4a38|c9bda9 efe7d8 3d4a44|e2d8c6 cbbd9f 5a4f45|a9a59b dcd8cd 383b3d`.trim().split(/[|\n]/).map(list);
/**
 * Trim of brick and plastered apartment and shop houses where it is painted, not the stone's own: cornices of sheet metal, window casings, belt courses. Off-whites and greys
 * most, then tans and browns, the dark greens, oxblood and black that North Beach paints its cornices, now and then a slate blue or a terracotta red.
 */
const MASONRY_TRIM = list(`
f2efe6 ebe6da e4ddcc d8d2c4 c9c6be b4b1aa a39f97 8e8a82 cbb48c b99d72 d6c9a6 9a8467
7a5e48 5e4636 2f463a 263a30 3f5a52 6e2c28 581f1f 3a3d3f 242628 4e5d6c b5683f 6b5d4f`);
/** Metal and boards on new houses besides black: zinc, bronze, rust, white, sage. */
const CLADDING = list("8b8f90 6b5f52 8a5238 dedcd6 76806f a89f92 5a666e c4b9a6");
const STONE = list("ddd2bd cfc4b0 e4dccb c8c0b2 d6cdbf bfb6a6 e0d6c2 d9d0c0 c4b8a2 e6dfd2");
const TERRACOTTA = list("e9e2d0 e6dcc4 ddd3bd f0ebdf d9d6cb e2d2b4 cfd2c8");
const GRANITE = list("a9a69f b8b4ac 97948d c2beb6 8c8a86 aaa098");
const CONCRETE = list("b9b5ab c6c1b5 a8a49b d2cdc1 9b9890 c9beac bcb8b0 ddd8cc");
const BRICKPAINT = list("e8e3d8 d9d3c6 b9b6ae 8e9ba3 6d7a74 c7ab8f 54606a a5503f ece9e2 3e4347");
const TOWER_METAL = list("8d9296 3a3d40 b9bdbf 5b5347 2b2d2f c9c6bd 6f7579 a59a86");
export const GOLD: RGB = [196, 152, 62];
/**
 * Chinatown's paint: cream, butter, mint, jade, salmon, pink, sky and white bodies, now and then an ochre, a red or a deep green one; trim in lacquer red, jade green, gold
 * and white, the colours of its balconies, cornices and signs.
 */
const CHINA_BODY = list("f1e6c8 f2d98a b9d8c0 9fc3a3 e8a98f e9c3c0 f4f1ea bcd3dc efe1b0 d8e4cf d9a441 a63a2c 3f6f4f f0d2a8 c8d8c4");
const CHINA_TRIM = list("a3261c 8e1f17 1f5a3a 2d6b4a c9a24b f4f1ea b8322a 245c45");
/** Jackson Square: the brick of the 1850s and 60s bare or painted cream, grey, ochre, oxblood; iron and trim dark green, black, cream, oxblood. */
const JACKSON_PAINT = list("e4dccb d6cfc2 b9b4aa c9a66e 7a3a2e 5f6a64 efe8d8 a58a6a");
const JACKSON_TRIM = list("2f463a 263a30 242628 3a3d3f e4ddcc d8d2c4 581f1f 6e2c28");
/** The cottages at the foot of Telegraph Hill: three in four of its low Victorians, Edwardians and cottages in boards painted in the pale colours of the hill, white trim (its flats stay stucco). */
const HILL_BODY = list("f1ece0 e6dcc6 d9e2e0 c9d6d0 efe3c8 dfe6ea e8d8cc d4d8c4 f4f2ec c7d3da e9e0b8 d8c9b8");

export interface Scheme {
  body: Mat;
  /** Second wall material: upper floors, gables, bay fronts. */
  body2: Mat;
  trim: Mat;
  accent: Mat;
  base: Mat;
  /** Walls that don't face the street: what was cheap, or what was there before the front was done anew. */
  side: Mat;
  /** Side walls of concrete posts and beams, filled in with `side`. */
  frame: Mat | null;
  roof: Mat;
  trimRgb: RGB;
  accentRgb: RGB;
  door: RGB;
  sash: number;
}

const mat = (layer: number, c: RGB, wear: number): Mat => ({ layer, r: c[0], g: c[1], b: c[2], wear });
const mul = (c: RGB, k: number): RGB => [Math.min(255, c[0] * k), Math.min(255, c[1] * k), Math.min(255, c[2] * k)];
const DOORS = list("5b2f22 3a2418 7a4a2a 1f2a33 6a1f1c 2f4238 101214 8a5b34 e8e4da 33465a");

export function roofMat(b: Building, pitched: boolean): Mat {
  const r = rnd(b.seed, 900);
  const c = b.roofColor;
  // roofColor: linear 0..1 or sRGB 0..255 from the aerial photo
  let rgb: RGB | null = null;
  if (c && c.length >= 3) rgb = c[0] > 1 || c[1] > 1 || c[2] > 1 ? [c[0], c[1], c[2]] : [c[0] * 255, c[1] * 255, c[2] * 255];
  const l = rgb ? (rgb[0] + rgb[1] + rgb[2]) / 3 : 110;
  const wood = b.style === "marina" || (rgb && rgb[0] > rgb[2] * 1.45);
  if (pitched) {
    if (wood && b.style !== "victorian" && b.style !== "edwardian") return mat(L.clay, [255, 246, 236], 0.4);
    const k = rgb ? Math.min(1.15, Math.max(0.55, l / 118)) : 0.6 + 0.6 * r;
    return mat(L.asphshingle, r < 0.5 ? [98 * k, 95 * k, 92 * k] : r < 0.8 ? [110 * k, 98 * k, 86 * k] : [84 * k, 90 * k, 96 * k], 0.4);
  }
  if (!rgb) return r < 0.55 ? mat(L.tar, mul([120, 116, 110], 0.7 + 0.5 * r), 0.5) : mat(L.membrane, mul([205, 204, 198], 0.75 + 0.3 * r), 0.7);
  return l > 128 ? mat(L.membrane, mul(rgb, 1.12), 0.7) : mat(r < 0.7 ? L.tar : L.membrane, mul(rgb, 1.08), 0.5);
}

const light = (c: RGB): number => 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2];
/** Sashes are painted white or dark on a pale trim. On a dark one they are black, or nearly white. */
function sashFor(t: RGB[], r: number): number {
  if (light(t[1]) < 160) return light(t[0]) < 130 || r < 0.35 ? 2 : r < 0.8 ? 1 : 0;
  return r < 0.44 ? 0 : r < 0.56 ? 7 : r < 0.68 ? 8 : r < 0.8 ? 4 : r < 0.92 ? 2 : 6;
}

/** Paint that is bought by the bucket for walls that nobody looks at. */
const DRAB = list("e3dcc9 d6cfc0 c9c6bc e9e6dc bfb9a8 cfd1cb d8c7b0 b7b9b5 c2b39c dcd9d0 a9aba4 e6dcc0 c8b8a4 b3bcbd d9c2b2");
/** Asbestos shingles, as they were nailed over old boards in the forties: white, grey, green, pink. */
const SHINGLE = list("d9d8d0 bfc1ba aab3a6 c9b2a8 b5aa98 cfcab8");
const BRICKS = [L.brickred, L.brickdark, L.brickbuff, L.brickpaint] as number[];

/** Material of the walls towards the neighbours and the yard. */
function sideOf(b: Building, body: Mat): { side: Mat; frame: Mat | null } {
  const q = (k: number) => rnd(b.seed, 2100 + k), st = b.style, k = q(0), wear = Math.min(0.8, body.wear + 0.16), old = !b.year || b.year < 1945;
  const c: RGB = [body.r, body.g, body.b], g = light(c), dull: RGB = q(1) < 0.45 ? [c[0] * 0.62 + g * 0.36, c[1] * 0.62 + g * 0.35, c[2] * 0.62 + g * 0.33] : pick(DRAB, q(2)), t = 0.86 + 0.16 * q(3);
  const same = { side: { ...body, wear }, frame: null }, of = (layer: number, rgb: RGB = dull, w = wear) => ({ side: mat(layer, mul(rgb, t), w), frame: null }), red: RGB = [232, 222, 214];
  if (b.wood || b.landmark) return same;
  if (st === "victorian" || st === "edwardian") {
    if (k < 0.40) return same;
    if (k < 0.66) return of(q(4) < 0.6 ? L.lap : L.drop);
    if (k < 0.80) return of(L.stucco);
    if (k < 0.93) return of(L.shake, pick(SHINGLE, q(5)), 0.5);
    return of(L.drop, [142, 124, 104], 0.8);       // boards that were never painted
  }
  if (st === "marina" || st === "midcentury") return k < 0.52 ? same : k < 0.80 ? of(q(4) < 0.7 ? L.lap : L.drop) : k < 0.92 ? of(L.stucco) : of(L.shake, pick(SHINGLE, q(5)), 0.5);
  if (st === "modern_res") return k < 0.6 ? same : of(L.stucco, q(4) < 0.5 ? dull : [196, 195, 190], body.wear);
  if (st === "apartment_old" || st === "commercial_old") {
    const large = b.stories >= 4 || st === "commercial_old", brick = BRICKS.includes(body.layer);
    if (!large) return k < 0.42 ? same : k < 0.72 ? of(q(4) < 0.6 ? L.lap : L.drop) : k < 0.88 ? of(L.stucco) : of(L.shake, pick(SHINGLE, q(5)), 0.5);
    if (k < (body.layer === L.stucco ? 0.34 : brick && body.layer !== L.brickbuff ? 0.3 : 0)) return same;
    const m = q(4);
    if (m < 0.36) return { side: mat(L.brickred, mul(red, t), wear), frame: old && q(6) < 0.5 ? mat(L.concrete, pick(CONCRETE, q(7)), wear) : null };
    if (m < 0.56) return of(L.brickpaint, pick(DRAB, q(2)));
    if (m < 0.80) return of(q(5) < 0.6 ? L.concrete : L.boardform, pick(CONCRETE, q(7)));
    return of(L.stucco);
  }
  if (st === "warehouse") return k < 0.6 ? same : k < 0.8 ? of(q(4) < 0.5 ? L.concrete : L.boardform, pick(CONCRETE, q(7))) : { side: mat(L.brickred, mul(red, t), wear), frame: q(6) < 0.6 ? mat(L.concrete, pick(CONCRETE, q(7)), wear) : null };
  if (st === "storefront") return k < 0.34 ? same : k < 0.56 ? of(L.stucco) : k < 0.74 ? of(L.lap) : k < 0.88 ? of(L.brickpaint, pick(DRAB, q(2))) : of(L.concrete, pick(CONCRETE, q(7)));
  return same;
}

export function scheme(b: Building): Scheme {
  const s = b.seed, q = (k: number) => rnd(s, k === 4 || k === 9 ? k + 1000 * (b.alt ?? 0) : k);
  const st: Style = b.style;
  const wear = 0.15 + 0.6 * q(1) * q(2) + (b.year && b.year < 1950 ? 0.08 : 0);
  let trio: RGB[], body: Mat, body2: Mat, sash = q(3) < 0.62 ? 0 : q(3) < 0.8 ? 1 : 2, base: Mat | null = null, trimLayer: number = L.trim;
  const roof = roofMat(b, false);
  if (st === "victorian") {
    trio = pick(VICTORIAN, q(4));
    const lay = q(5) < 0.58 ? L.drop : q(5) < 0.9 ? L.lap : L.stucco;
    body = mat(lay, trio[0], wear);
    body2 = mat(q(6) < 0.7 ? L.fish : lay, q(7) < 0.4 ? mul(trio[0], 0.86) : trio[0], wear);
    sash = sashFor(trio, q(3));
  } else if (st === "edwardian") {
    trio = pick(q(8) < 0.7 ? VICTORIAN : STUCCO, q(4));
    const lay = q(5) < 0.55 ? L.lap : q(5) < 0.82 ? L.stucco : L.drop;
    body = mat(lay, trio[0], wear);
    body2 = q(6) < 0.25 ? mat(L.shake, q(7) < 0.5 ? [120, 96, 74] : trio[0], wear) : body;
    if (light(trio[1]) < 160) sash = sashFor(trio, q(3));
  } else if (st === "marina") {
    trio = pick(STUCCO, q(4));
    body = body2 = mat(L.stucco, trio[0], wear);
    sash = q(3) < 0.55 ? 0 : 3;
  } else if (st === "midcentury") {
    trio = pick(STUCCO, q(4));
    body = mat(L.stucco, trio[0], wear);
    body2 = q(6) < 0.25 ? mat(L.lap, trio[0], wear) : q(6) < 0.4 ? mat(L.slat, [225, 215, 205], wear) : body;
    sash = q(3) < 0.65 ? 5 : 0;
  } else if (st === "modern_res") {
    trio = pick(MODERN, q(4));
    const k = q(5), m = q(6), t = q(7) < 0.36 ? trio[2] : q(7) < 0.62 ? trio[1] : pick(CLADDING, q(9));
    body = k < 0.5 ? mat(L.stucco, trio[0], wear * 0.7) : k < 0.78 ? mat(L.trim, trio[0], wear * 0.6) : k < 0.88 ? mat(L.brickred, [225, 215, 210], wear) : k < 0.95 ? mat(L.brickbuff, [240, 235, 228], wear) : mat(L.brickdark, [255, 248, 244], wear);
    body2 = m < 0.32 ? mat(L.slat, [235, 225, 215], wear * 0.6) : m < 0.58 ? mat(L.corr, t, 0.3) : mat(L.trim, t, 0.3);
    sash = q(3) < 0.8 ? 2 : 5;
  } else if (st === "apartment_old") {
    const large = b.stories >= 5, k = q(5), plain = large ? 0.32 : 0.5, stone = large ? 0.46 : 0.5;
    trio = pick(q(8) < (large ? 0.85 : 0.35) ? MASONRY : STUCCO, q(4));
    body = k < plain ? mat(L.stucco, trio[0], wear) : k < stone ? mat(L.ashlar, pick(TERRACOTTA, q(10)), wear) : k < 0.72 ? mat(L.brickred, mul([238, 230, 224], 0.8 + 0.25 * q(9)), wear) : k < 0.88 ? mat(L.brickbuff, mul([245, 240, 232], 0.8 + 0.2 * q(9)), wear) : mat(L.brickdark, [255, 245, 240], wear);
    body2 = body;
    if (k >= plain) { const t = pick(TERRACOTTA, q(10)); trio = [t, t, trio[2]]; trimLayer = L.trim; }
    // brick or plaster: the trim painted in a colour of its own in half the houses (stone keeps its own)
    if ((k < plain || k >= stone) && q(17) < 0.55) trio = [trio[0], pick(MASONRY_TRIM, q(18)), trio[2]];
  } else if (st === "commercial_old") {
    const k = q(5), t = pick(q(6) < 0.5 ? TERRACOTTA : STONE, q(4));
    trio = [t, mul(t, 1.03), pick(GRANITE, q(7))];
    if ((k < 0.6 || k >= 0.86) && q(17) < 0.5) trio[1] = pick(MASONRY_TRIM, q(18));
    body = k < 0.3 ? mat(L.brickred, [225, 218, 212], wear) : k < 0.5 ? mat(L.brickbuff, [240, 235, 228], wear) : k < 0.6 ? mat(L.brickdark, [255, 248, 244], wear) : k < 0.86 ? mat(L.ashlar, t, wear) : mat(L.stucco, t, wear);
    body2 = mat(L.ashlar, t, wear);
    base = q(11) < 0.5 ? mat(L.granite, pick(GRANITE, q(12)), 0.4) : body2;
    sash = q(3) < 0.4 ? 4 : q(3) < 0.75 ? 2 : 6;
  } else if (st === "warehouse") {
    const k = q(5);
    trio = [pick(CONCRETE, q(4)), pick(CONCRETE, q(6)), hex("3a4146")];
    body = k < 0.42 ? mat(L.brickred, mul([235, 228, 222], 0.75 + 0.3 * q(9)), wear + 0.15) : k < 0.55 ? mat(L.brickdark, [255, 248, 244], wear) : k < 0.72 ? mat(L.brickpaint, pick(BRICKPAINT, q(9)), wear) : k < 0.93 ? mat(L.concrete, pick(CONCRETE, q(9)), wear + 0.2) : mat(L.corr, pick(CONCRETE, q(9)), wear + 0.2);
    body2 = body;
    sash = q(3) < 0.5 ? 2 : q(3) < 0.75 ? 4 : 5;
  } else if (st === "storefront") {
    trio = pick(q(8) < 0.5 ? STUCCO : MODERN, q(4));
    const k = q(5);
    body = k < 0.5 ? mat(L.stucco, trio[0], wear) : k < 0.72 ? mat(L.brickpaint, pick(BRICKPAINT, q(9)), wear) : k < 0.88 ? mat(L.brickred, [230, 222, 216], wear) : mat(L.lap, trio[0], wear);
    body2 = body;
    sash = q(3) < 0.5 ? 2 : 5;
  } else if (st === "office_mid") {
    const c = pick(CONCRETE, q(4));
    trio = [c, mul(c, 1.05), pick(TOWER_METAL, q(6))];
    body = q(5) < 0.62 ? mat(L.concrete, c, wear) : q(5) < 0.8 ? mat(L.boardform, c, wear) : mat(L.ashlar, pick(STONE, q(4)), wear);
    body2 = mat(L.trim, trio[2], 0.2);
    sash = q(3) < 0.6 ? 2 : 6;
  } else if (st === "tower_glass") {
    const c = pick(TOWER_METAL, q(4));
    trio = [c, c, mul(c, 0.7)];
    body = mat(L.trim, c, 0.12);
    body2 = mat(L.trim, trio[2], 0.1);
    base = mat(L.granite, pick(GRANITE, q(7)), 0.3);
    sash = q(3) < 0.5 ? 5 : 2;
  } else if (st === "tower_stone" || st === "civic") {
    const c = pick(q(5) < 0.5 ? STONE : q(5) < 0.75 ? TERRACOTTA : GRANITE, q(4));
    trio = [c, mul(c, 1.02), pick(GRANITE, q(6))];
    body = mat(st === "tower_stone" && q(5) > 0.9 ? L.brickbuff : L.ashlar, c, wear * 0.8);
    body2 = body;
    base = mat(L.granite, q(7) < 0.5 ? c : trio[2], 0.35);
    sash = q(3) < 0.4 ? 4 : q(3) < 0.7 ? 6 : 2;
  } else if (st === "church") {
    // stucco, brick or stone: boards only on a small chapel (under 9 m), where they are kept painted
    trio = pick(STUCCO, q(4));
    const k = q(5), small = Math.max(...b.parts.map((p) => p.y1)) - b.base < 9;
    body = small && k < 0.2 ? mat(L.lap, trio[1], Math.min(wear, 0.25)) : k < 0.55 ? mat(L.stucco, trio[0], wear) : k < 0.72 ? mat(L.brickred, [232, 224, 218], wear) : k < 0.8 ? mat(L.brickbuff, [240, 235, 228], wear) : mat(L.ashlar, pick(STONE, q(9)), wear);
    body2 = body;
  } else {
    trio = pick(q(8) < 0.5 ? STUCCO : VICTORIAN, q(4));
    // a school's or the city's shed is plastered
    const pub = b.use === "school" || b.use === "civic";
    body = body2 = mat(pub || q(5) < 0.4 ? L.stucco : q(5) < 0.75 ? L.lap : L.corr, trio[0], wear + 0.1);
  }
  if (b.wood) body = body2 = mat(q(5) < 0.45 ? L.lap : q(5) < 0.7 ? L.drop : L.shake, trio[0], wear + 0.15);
  const col = b.color;
  if (col && col.length >= 3) {
    const f = col[0] > 1 || col[1] > 1 || col[2] > 1 ? 1 : 255;
    const c: RGB = [col[0] * f, col[1] * f, col[2] * f];
    const natural = body.layer === L.brickred || body.layer === L.brickdark || body.layer === L.brickbuff;
    if (!natural) { const same = body2 === body; body = { ...body, r: c[0], g: c[1], b: c[2] }; if (same) body2 = body; }
  }
  // the part of town: Chinatown's paint, Jackson Square's bare brick and iron, the hill's boards, the granite at the foot of the Financial District
  const dq = (k: number) => rnd(s, 3000 + k + 1000 * (b.alt ?? 0)), low = b.stories <= 4, tall = st === "office_mid" || st === "tower_glass" || st === "tower_stone" || st === "civic";
  let wearOf = wear;
  if (b.district === "chinatown" && !tall && st !== "modern_res" && st !== "church") {
    const brick = BRICKS.includes(body.layer) && body.layer !== L.brickpaint;
    // painted as in the photograph: that stays
    if (!col && (!brick || dq(1) < 0.7)) {
      const c = pick(CHINA_BODY, dq(2)), lay = body.layer === L.stucco || dq(3) < 0.55 ? L.stucco : brick ? L.brickpaint : body.layer === L.lap || body.layer === L.drop ? body.layer : L.stucco;
      body = mat(lay, c, wear); body2 = body;
    }
    const t = pick(CHINA_TRIM, dq(4));
    trio = [trio[0], dq(5) < 0.75 ? t : trio[1], pick(CHINA_TRIM, dq(6))];
    wearOf = Math.min(0.85, wear + 0.12);
  } else if (b.district === "jackson" && low && (st === "commercial_old" || st === "warehouse" || st === "storefront" || st === "apartment_old")) {
    const k = dq(1);
    body = k < 0.5 ? mat(L.brickred, mul([236, 226, 218], 0.82 + 0.22 * dq(2)), 0.1) : k < 0.65 ? mat(L.brickdark, [255, 246, 240], 0.1) : k < 0.9 ? mat(L.brickpaint, pick(JACKSON_PAINT, dq(3)), 0.1) : mat(L.ashlar, pick(STONE, dq(3)), 0.1);
    body2 = body;
    const iron = pick(JACKSON_TRIM, dq(4));
    trio = [trio[0], dq(5) < 0.6 ? iron : pick(MASONRY_TRIM, dq(6)), iron];
    base = mat(L.trim, iron, 0.1);
    wearOf = 0.06 + 0.1 * dq(7);
    sash = dq(8) < 0.6 ? 2 : 4;
  } else if (b.district === "fidi" && (tall || st === "commercial_old")) {
    base = mat(L.granite, pick(GRANITE, dq(1)), 0.2);
    wearOf = 0.08 + 0.12 * dq(2);
  } else if (b.district === "hill" && b.stories <= 3 && (st === "victorian" || st === "edwardian" || st === "marina") && dq(7) < 0.75) {
    const c: RGB = col && col.length >= 3 ? [body.r, body.g, body.b] : pick(HILL_BODY, dq(1)), lay = dq(2) < 0.45 ? L.lap : dq(2) < 0.7 ? L.drop : L.shake;
    body = mat(lay, lay === L.shake && dq(3) < 0.5 && !col ? [150, 120, 92] : c, wear);
    body2 = dq(4) < 0.3 ? mat(L.shake, c, wear) : body;
    trio = [c, dq(5) < 0.8 ? [244, 242, 236] : pick(VICTORIAN, dq(6))[1], trio[2]];
  }
  if (wearOf !== wear) { body = { ...body, wear: wearOf }; body2 = { ...body2, wear: body2.layer === body.layer ? wearOf : body2.wear }; }
  if (st === "apartment_old" && q(15) < 0.8 && b.district !== "jackson") {
    // the street floor in blocks, or in a tone that hides what the street does to it
    const c: RGB = body.layer === L.stucco ? [body.r, body.g, body.b] : trio[1];
    base = q(15) < 0.42 ? mat(L.ashlar, mul(c, 0.8 + 0.18 * q(16)), wear + 0.1) : mat(L.stucco, mul(c, 0.62 + 0.28 * q(16)), wear + 0.1);
  } else if ((st === "victorian" || st === "edwardian") && q(15) < 0.3) base = { ...body, ...(() => { const c = mul(q(15) < 0.12 ? trio[2] : [body.r, body.g, body.b], 0.72 + 0.2 * q(16)); return { r: c[0], g: c[1], b: c[2] }; })(), wear: wear + 0.08 };
  return {
    body, body2, trim: mat(trimLayer, trio[1], wear * 0.6), accent: mat(L.trim, trio[2], wear * 0.6), base: base ?? body, ...sideOf(b, body), roof,
    trimRgb: trio[1], accentRgb: trio[2], door: q(13) < 0.35 ? trio[2] : pick(DOORS, q(14)), sash,
  };
}

/** How different two walls look: distance in a rough opponent space, 0..100 and more. */
function apart(a: Mat, b: Mat): number {
  const lab = (m: Mat): RGB => { const r = m.r / 255, g = m.g / 255, l = m.b / 255; return [100 * (0.3 * r + 0.59 * g + 0.11 * l), 110 * (r - g), 65 * (0.5 * (r + g) - l)]; };
  const p = lab(a), q = lab(b);
  return Math.hypot(p[0] - q[0], (p[1] - q[1]) * 1.6, (p[2] - q[2]) * 1.2) + (a.layer === b.layer ? 0 : 5);
}

/** Gives every building of a tile paint that its neighbours don't have. Always the same for the same file. */
export function paintStreet(list: Building[]): void {
  const box = list.map((b) => {
    const o = [Infinity, Infinity, -Infinity, -Infinity], r = b.parts[0]?.ring ?? [];
    for (let i = 0; i < r.length; i += 2) { o[0] = Math.min(o[0], r[i]); o[1] = Math.min(o[1], r[i + 1]); o[2] = Math.max(o[2], r[i]); o[3] = Math.max(o[3], r[i + 1]); }
    return o;
  });
  const done: { i: number; body: Mat }[] = [];
  const set = (i: number, tries: number) => {
    const b = list[i], o = box[i], near = done.flatMap((d) => {
      const e = box[d.i], g = Math.hypot(Math.max(o[0] - e[2], e[0] - o[2], 0), Math.max(o[1] - e[3], e[1] - o[3], 0));
      return g < 14 ? [{ body: d.body, k: g < 2.5 ? 1 : 1.8 }] : [];
    });
    let best = -1, alt = 0, body: Mat | null = null;
    for (let a = 0; a < tries; a++) {
      b.alt = a;
      const m = scheme(b).body, far = Math.min(22, ...near.map((n) => apart(m, n.body) * n.k));
      if (far > best) { best = far; alt = a; body = m; }
      if (far >= 22) break;
    }
    b.alt = alt;
    if (body) done.push({ i, body });
  };
  // painted as in the photograph: those stay
  list.forEach((b, i) => { if (!b.landmark && b.color) set(i, 1); });
  list.forEach((b, i) => { if (!b.landmark && !b.color) set(i, 12); });
}
