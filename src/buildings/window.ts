import { BOARD, FURNISHED, HALL, HALL_ROOMS, HOME_ROOMS, L, LOOKS, MORE_ROOMS, MORE_SHOPS, SASH, SASH_COLORS, SASH_TABLE, SHOP_KINDS, SILL_LAYER, SPILL, USE } from "./layers";
import { NIGHT } from "../core/accents";

const f = (v: number) => (Number.isInteger(v) ? `${v}.0` : String(+v.toFixed(5)));
const v3arr = (a: readonly (readonly number[])[]) => `vec3[${a.length}](${a.map((c) => `vec3(${c.map((v) => f((v / 255) ** 2.2)).join(",")})`).join(",")})`;

/** Also for what stands in the shops (furniture.ts). */
export const LAMPS_GLSL = /* glsl */ `
/** What a shop sells, from its light byte, 11 for a hall (HALL). */
float shopKind(float b) { return b > ${f(HALL - 0.5)} ? 11.0 : min(floor(b / 23.0), ${f(SHOP_KINDS - 1)}); }
/** Whether a shop is open: bars until two, laundromats, corner stores and restaurants until eleven or so, the others until seven to nine. */
bool shopOpen(int k, vec4 H, float t) { return t < (k == 8 ? 25.6 + 0.5 * H.x : k == 3 || k == 4 || k == 7 ? 21.8 + 1.8 * H.x : k == 2 ? 18.5 + 3.0 * H.x : 18.6 + 2.6 * H.x * H.x) || t > (k == 8 ? 39.0 : 31.5) + 2.0 * H.y; }
/** What every second shop leaves on when it closes: one lamp over the counter or before the back wall. at: metres from the middle of the room and from its front, W: its width. */
vec3 leftOn(float room, vec4 H, vec2 at, float W) {
  int k = int(room); float t = fClock.x < 12.0 ? fClock.x + 24.0 : fClock.x;
  if (k > 9 || H.z < 0.5 || shopOpen(k, H, t)) return vec3(0.0);
  vec2 d = (at - vec2((H.y - 0.5) * 0.55 * W, 3.9 + 1.3 * H.w)) / vec2(1.5, 1.25);
  return mix(vec3(1.0, 0.72, 0.44), vec3(0.92, 0.98, 1.0), k == 0 || k == 4 || k == 7 ? 0.9 : step(0.7, fract(H.w * 5.0))) * (0.004 + 0.075 * exp(-dot(d, d))) * fClock.z * mix(0.3, ${f(NIGHT.shop)}, fClock.y);
}
/** Lights of a room at this hour. Two groups of the room's pictures (1 ceiling, 2 lamps, 3 television, 4 hall) and their colours. h: room, H: household. */
void roomLamps(int use, vec4 h, vec4 H, float room, out int g1, out vec3 c1, out int g2, out vec3 c2) {
  g1 = 1; g2 = 0; c1 = vec3(0.0); c2 = vec3(0.0);
  float t = fClock.x < 12.0 ? fClock.x + 24.0 : fClock.x, scale = fClock.z * mix(0.10, 1.0, fClock.y);
  vec3 warm = mix(vec3(1.0, 0.50, 0.19), vec3(1.0, 0.65, 0.35), fract(h.w * 7.3));
  if (use == ${USE.home} || use == ${USE.hotel}) {
    // in bed by eleven, half of them; one in eight is away
    float u = clamp(H.y, 0.03, 0.97), bed = 23.0 + log(u / (1.0 - u)) * (u < 0.5 ? 0.62 : 0.9) + (h.y - 0.5) * 1.3;
    bool up = H.z > 0.12 && ((t > 16.9 + 2.4 * H.x + h.y * 0.8 && t < bed) || (t > 29.7 + 2.3 * H.x && t < 31.9 + h.y));
    bool on = up ? h.x < (t > 29.0 ? 0.42 : use == ${USE.hotel} ? 0.55 : 0.72) : h.x > 0.976 && t > 18.0 && t < 31.0;
    if (!on) return;
    float level = ${f(0.30 * NIGHT.home)} * exp2(-4.3 * pow(h.z, 0.85)) * scale, s = up ? h.w : 0.95;
    bool kitchen = room == 3.0 || room == 9.0 || room == 11.0;
    if (fract(h.w * 13.7) < (kitchen ? 0.65 : 0.10)) warm = mix(vec3(1.0, 0.80, 0.58), vec3(0.95, 0.97, 1.0), step(0.93, h.y));
    float shot = floor(fClock.w / (1.3 + 2.6 * h.y) + h.z * 40.0), a = fh1(shot * 0.137 + h.x), b = fh1(shot * 0.311 + h.y);
    vec3 tv = mix(vec3(0.50, 0.63, 0.92), vec3(0.76, 0.78, 0.84), b * b) * (0.25 + 0.9 * a * a + 0.08 * sin(fClock.w * 9.0 + a * 40.0)) * 0.020 * scale;
    if (kitchen) { c1 = warm * max(level, 0.05 * scale); if (s > 0.6) { g2 = 2; c2 = warm * 0.03 * scale; } }
    else if (s < 0.30) c1 = warm * level;
    else if (s < 0.60) { g1 = 2; c1 = warm * level * 0.9; }
    else if (s < 0.70) { c1 = warm * level * 0.6; g2 = 2; c2 = warm * level * 0.7; }
    else if (s < 0.79) { g1 = 2; c1 = warm * min(level, 0.04 * scale); g2 = 3; c2 = tv; }
    else if (s < 0.89) { g1 = 3; c1 = tv; }
    else { g1 = 4; c1 = warm * (0.012 + 0.03 * h.z) * scale; }
    return;
  }
  if (use == ${USE.office}) {
    // whole floors stay lit for the cleaners; single rooms for whoever works late
    float busy = t < 18.0 ? 0.92 : t < 23.0 ? mix(0.78, 0.14, (t - 18.0) / 5.0) : t < 30.0 ? 0.08 : t < 32.5 ? mix(0.1, 0.85, (t - 30.0) / 2.5) : 0.92;
    c1 = mix(vec3(1.0, 0.82, 0.60), vec3(0.93, 0.97, 1.0), h.w * h.w) * step(mix(H.x, h.x, 0.55), busy) * ${f(0.30 * NIGHT.office)} * exp2(-1.6 * h.z) * scale;
  } else if (use == ${USE.shop}) {
    // when they are closed a light all over the room in one of eight, a glimmer in two more, and what leftOn says
    int k = int(room); bool dim = k == 8 || k == 3, cool = k == 0 || k == 4 || k == 7 || k == 11 && H.x > 0.9;
    float open = shopOpen(k, H, t) ? 1.0 : H.z >= 0.88 ? 0.03 : 0.006 * step(0.7, H.z);
    if (k == 10) open = 0.02 * step(0.88, H.z);
    if (k == 11) open = t > 23.5 && t < 30.0 ? 0.5 : 1.0;   // halls are never dark
    c1 = (cool ? mix(vec3(1.0, 0.90, 0.74), vec3(0.94, 0.98, 1.0), H.w) : dim ? mix(vec3(1.0, 0.63, 0.34), vec3(1.0, 0.74, 0.48), H.w) : mix(vec3(1.0, 0.70, 0.42), vec3(1.0, 0.86, 0.68), H.w))
      * open * (dim ? 0.06 : cool ? 0.12 : 0.13) * exp2(-1.3 * fract(H.z * 7.0)) * fClock.z * mix(0.3, ${f(NIGHT.shop)}, fClock.y);
  } else if (use == ${USE.church}) c1 = vec3(1.0, 0.66, 0.34) * step(17.5, t) * step(t, 21.5) * 0.10 * step(h.z, 0.7) * scale;
  else if (use == ${USE.service}) c1 = warm * step(17.5, t) * step(t, 23.0 + 1.5 * h.y) * step(h.x, 0.13) * 0.14 * exp2(-3.0 * h.z) * scale;
  else c1 = vec3(1.0, 0.74, 0.48) * step(17.0, t) * step(t, 31.0 + h.x) * step(H.z, 0.9) * 0.16 * exp2(-1.8 * H.w) * scale;
}
`;

/**
 * The window shader. From the front to the back: reveal, sash (unless it is geometry), glass, things on the sill, curtain or blind, room.
 * Rooms are boxes seen through pictures with one layer per group of lights (blender/facades/rooms.py), mixed here by household and hour.
 * What the glass mirrors comes from \`mirrorCity\`: a march through the height map of roofs and tree crowns, the sky cube beyond.
 */
export const WINDOW_GLSL = /* glsl */ `
const vec4 F_SA[${SASH_TABLE.length}] = vec4[${SASH_TABLE.length}](${SASH_TABLE.map((s) => `vec4(${s.slice(0, 4).map(f).join(",")})`).join(",")});
const vec4 F_SB[${SASH_TABLE.length}] = vec4[${SASH_TABLE.length}](${SASH_TABLE.map((s) => `vec4(${s.slice(4, 8).map(f).join(",")})`).join(",")});
const vec3 F_SASH[${SASH_COLORS.length}] = ${v3arr(SASH_COLORS)};
/** Which of the later rooms a shop of a kind has, by its look (LOOKS), -1: the usual one of its kind. */
const float F_LOOKS[${SHOP_KINDS * 4}] = float[${SHOP_KINDS * 4}](${Array.from({ length: SHOP_KINDS * 4 }, (_, i) => f(i % 4 ? (LOOKS[i >> 2]?.[(i % 4) - 1] ?? -1) : -1)).join(",")});

/** A picture of a room, with its colours as strong as sat says. */
vec3 froom(vec3 at, float lod, float sat) { vec3 c = flin(textureLod(fRooms, at, lod).rgb); return mix(vec3(dot(c, vec3(0.3, 0.59, 0.11))), c, sat); }
#ifdef FAC_ROOM
uniform highp sampler2DArray fFar;
/** The same for the bare room of a shop, whose day (g 0) and lamps (1) are one picture: their sum, and in its fourth channel the lamps' share (pack_rooms.py). */
vec3 fshell(vec3 at, float g, float lod) { vec4 q = textureLod(fRooms, at, lod); float t = pow(q.a, 2.2); return flin(q.rgb) * (g < 0.5 ? (1.0 - t) / 0.3 : t); }
/** How far from the window the first thing is that the picture of a room shows at c (-1..1), and how thick it is, both 0..1 of the depth of the room. */
vec2 roomFar(vec2 c, float at) {
  // one texel, not the mean of four: between a lamp and the wall behind it there is nothing. 11 bits for the distance to the wall, 5 for how thick (pack_rooms.py)
  ivec2 n = textureSize(fFar, 0).xy; uvec2 v = uvec2(texelFetch(fFar, ivec3(clamp(ivec2((c * 0.5 + 0.5) * vec2(n)), ivec2(0), n - 1), int(at)), 0).rg * 255.0 + 0.5);
  float t = float(v.y & 31u) / 31.0; return vec2(min(1.0 / max(max(abs(c.x), abs(c.y)), 1e-3) - 1.0, 1.0) - float((v.x << 3u) | (v.y >> 5u)) / 2047.0, t * t * (0.5 / 6.0));
}
/** The same close up, where a texel is larger than a pixel: the outline runs between the texels, along the line where what stands in front weighs as much as what is behind it. */
vec2 roomEdge(vec2 c, float at) {
  ivec2 n = textureSize(fFar, 0).xy; vec2 p = (c * 0.5 + 0.5) * vec2(n) - 0.5, f = fract(p); ivec2 i = ivec2(floor(p)); vec4 far, thick, w = vec4((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
  for (int k = 0; k < 4; k++) { uvec2 v = uvec2(texelFetch(fFar, ivec3(clamp(i + ivec2(k & 1, k >> 1), ivec2(0), n - 1), int(at)), 0).rg * 255.0 + 0.5); far[k] = float((v.x << 3u) | (v.y >> 5u)) / 2047.0; thick[k] = float(v.y & 31u) / 31.0; }
  float m = max(max(far.x, far.y), max(far.z, far.w)); vec4 g = step(vec4(m - 0.02), far);
  if (dot(w, g) < 0.5) { vec4 r = far * (1.0 - g) - g; m = max(max(r.x, r.y), max(r.z, r.w)); g = step(vec4(m - 0.02), r); }
  w *= g; w /= max(dot(w, vec4(1.0)), 1e-4); float t = dot(w, thick);
  return vec2(min(1.0 / max(max(abs(c.x), abs(c.y)), 1e-3) - 1.0, 1.0) - dot(w, far), t * t * (0.5 / 6.0));
}
#endif
float bcov(float x, float lo, float hi, float w) { return clamp((x - lo) / w + 0.5, 0.0, 1.0) - clamp((x - hi) / w + 0.5, 0.0, 1.0); }
float faa(float x, float lo, float hi, float w) { return smoothstep(lo - w, lo + w, x) - smoothstep(hi - w, hi + w, x); }

/** Share of the pixel that is glass at q in an opening of size op; e: distance to the nearest bar, id: pane. */
float panes(vec2 q, vec2 op, vec4 A, vec4 B, bool top, vec2 fw, out vec2 e, out vec2 id) {
  float y0 = top ? B.x * op.y : 0.0, y1 = top ? op.y : B.x * op.y, fr = B.y, mw = B.z;
  vec2 n = top ? A.xy : A.zw;
  float fb = (top && B.x > 0.0) ? fr * 0.38 : fr, ft = (!top && B.x < 1.0) ? fr * 0.38 : fr;
  vec2 lo = vec2(fr, y0 + fb), hi = vec2(op.x - fr, y1 - ft), sz = (hi - lo + mw) / n;
  vec2 g = (q - lo + mw * 0.5) / sz; id = clamp(floor(g), vec2(0.0), n - 1.0);
  vec2 c = q - lo - id * sz, s = sz - mw;
  e = min(c, s - c); id += top ? 7.0 : 0.0;
  return bcov(c.x, 0.0, s.x, fw.x) * bcov(c.y, 0.0, s.y, fw.y);
}

// ------------------------------------------------------------------------------------------------ what is lit

/** Three keys: the window, the room it belongs to (windows of a bay share one) and the household on this floor. id: cell of the pattern, sd: seed. */
void windowKeys(vec2 id, float wide, float sd, out vec4 h, out vec4 hr, out vec4 hf) {
  float rk = floor(sd / 8.0) + vFhome.y * 1.7;
  h = vec4(fh3(vec3(id, sd + vFhome.y * 1.3) + vFhome.x * 61.0), fh3(vec3(id.yx + 17.0, sd + 3.0 + vFhome.y)), fh3(vec3(id + 41.0, sd + 9.0 + vFhome.y * 0.7) + vFhome.x * 37.0), fh3(vec3(id.yx + 73.0, sd + 21.0 + vFhome.y)));
  hr = vec4(fh3(vec3(id, rk) + vFhome.x * 53.0), fh3(vec3(id.yx + 5.0, rk + 3.0) + vFhome.x * 71.0), fh3(vec3(id + 31.0, rk + 11.0) + vFhome.x * 29.0), fh3(vec3(id.yx + 47.0, rk + 23.0) + vFhome.x * 83.0));
  float fk = vFhome.y + id.y * 3.0 + (wide * id.x > 0.0 ? floor(id.x / 4.0) * 7.0 : 0.0);
  hf = vec4(fh3(vec3(vFhome.x * 97.0, fk, 1.0)), fh3(vec3(vFhome.x * 79.0, fk, 5.0)), fh3(vec3(vFhome.x * 67.0, fk, 9.0)), fh3(vec3(vFhome.x * 59.0, fk, 13.0)));
}
#ifdef FAC_PANE
/** Light that shops throw on what is before them (SPILL, Sink.spill), to be added to the picture. */
vec3 spilled() {
  int kind = int(vFid.x); vec3 alb = flin(vFtint.rgb);
  if (kind == ${SPILL.board}) {
    // around a board: letters shine sideways, too
    int mark = int(vFdat.x * 255.0 + 0.5); bool box = (mark >> 5) == ${BOARD.box}; vec2 half_ = vFwin.xy * vec2(0.05, 0.0125), d = max(abs(vFuv) - half_, 0.0);
    // the letters stand in the middle of their board
    float edge = smoothstep(0.55, 0.12, length(d)), r = length(max(abs(vFuv) - half_ * (box ? vec2(1.0) : vec2(0.62, 0.3)), 0.0));
    return alb * boardLight(mark, vFid.y) * edge * edge * (box ? 0.20 * exp(-r * 6.0) + 0.05 : 0.42 * exp(-r * 3.4));
  }
  if (kind == ${SPILL.home}) {
    // from a flat: as much as its curtains let through
    int use = int(vFdat.x * 255.0 + 0.5), a1, a2; vec2 cell = vFwin.xy * vec2(0.05, 0.025); vec4 h, hr, home; vec3 l1, l2; windowKeys(floor(vFuv / cell), cell.x, vFid.y, h, hr, home);
    roomLamps(use, hr, home, use == ${USE.home} ? floor(hr.x * ${f(HOME_ROOMS - 0.01)}) : 0.0, a1, l1, a2, l2);
    float w = h.x < 0.55 ? fract(home.w * 3.7) : fract(h.x * 7.31), through = use != ${USE.home} ? 0.7 : w < 0.13 ? 1.0 : w < 0.54 ? 0.75 : 0.5;
    return flin(vFwin2.rgb / 255.0) * (l1 + l2) * 0.20 * through;
  }
  vec4 hf = fract(vFid.y * vec4(0.618034, 0.754878, 0.569840, 0.819173)); int g1, g2; vec3 c1, c2;
  roomLamps(${USE.shop}, hf.wxyz, hf, shopKind(vFid.y), g1, c1, g2, c2);
  if (kind == ${SPILL.near}) return alb * c1 * 0.20 * vFtint.a;
  // what a spot on the ground sees of the glass: a rectangle upright on the same plane, less the part below the riser
  float w = vFwin.x * 0.05, y = max(vFuv.y, 0.04), x0 = -w - vFuv.x, x1 = w - vFuv.x, lo = length(vec2(vFwin.y * 0.025, y)), hi = length(vec2(vFwin.z * 0.025, y));
  float F = (y / lo * (atan(x1 / lo) - atan(x0 / lo)) - y / hi * (atan(x1 / hi) - atan(x0 / hi))) * 0.159155;
  float grain = texture(fNoise, vFuv * vec2(0.9, 0.9)).b * 0.5 + fnoise(vFuv * 0.23 + vFid.y) * 0.9;
  return alb * c1 * max(F, 0.0) * 0.36 * (0.35 + grain) * smoothstep(4.4, 1.6, vFuv.y) * smoothstep(w + 1.6, w - 0.4, abs(vFuv.x));
}
#endif

// ------------------------------------------------------------------------------------------------ curtains and blinds

/** Horizontal slats seen at the slope m (rise per metre inwards): share covered by them, light on them, sun on them. */
void slats(float y, float ps, float th, float m, vec3 L, float px, out float a, out float shade, out float sun) {
  float sn = sin(th), cs = cos(th), v = sn - m * cs, cov = clamp(abs(v) * 1.1, 0.06, 1.0), w = px / ps, fr = fract(y / ps), vis = 1.0 - smoothstep(0.2, 0.55, w);
  a = mix(cov, 1.0 - smoothstep(cov - w, cov + w, fr) * (1.0 - smoothstep(1.0 - w, 1.0, fr)), vis);
  float up = step(0.0, v), g = clamp(fr / cov, 0.0, 1.0);
  shade = mix(0.82, mix(1.0 - 0.45 * g, 0.62 + 0.46 * g, up), vis) * mix(0.68, 1.0, up);
  sun = clamp((up * 2.0 - 1.0) * (cs * L.y + sn * L.z) / max(L.z, 0.15), 0.0, 2.0) * mix(0.75, 0.55 + 0.45 * smoothstep(0.15, 0.4, up > 0.5 ? g : 1.0 - g), vis);
}

/**
 * What hangs behind the glass at q (metres in an opening op). r: four random numbers, s: view slopes, L: sun in the wall's frame, px: pixel size.
 * a: share covered, c: colour with the shade of its folds, tr: how much of the room's light comes through, sun: sun relative to a flat sheet.
 */
void covering(int type, vec2 q, vec2 op, vec4 r, vec2 s, vec3 L, float px, out float a, out vec3 c, out float tr, out float sun) {
  float W = op.x, H = op.y, x = q.x / W, y = q.y / H, k3 = fract(r.z * 5.17), fine = 1.0 - smoothstep(0.008, 0.035, px);
  a = 0.0; tr = 0.3; sun = 1.0;
  c = r.z < 0.34 ? vec3(0.60, 0.58, 0.53) : r.z < 0.52 ? vec3(0.62, 0.62, 0.61) : r.z < 0.64 ? vec3(0.42, 0.35, 0.25) : r.z < 0.72 ? vec3(0.17, 0.21, 0.28) : r.z < 0.79 ? vec3(0.33, 0.14, 0.10) : r.z < 0.87 ? vec3(0.26, 0.31, 0.24) : r.z < 0.94 ? vec3(0.34, 0.34, 0.35) : vec3(0.48, 0.34, 0.14);
  // every household draws them at its own moment in the evening
  float drawn = smoothstep(0.75 * r.w, 0.75 * r.w + 0.2, fClock.y) * step(0.35, r.x);
  if (type == 1 || type == 2) {
    // drapes: gathered at the sides, some held back; 2 is drawn shut
    bool tied = type == 1 && r.w < 0.42, one = type == 1 && r.y < 0.2;
    float side = one ? (r.x < 0.5 ? x : 1.0 - x) : min(x, 1.0 - x), top = type == 2 ? 0.51 : 0.13 + 0.16 * r.y, w = top + 0.012 * sin(q.y * 4.0 + r.x * 30.0);
    if (tied) { float u = (y - 0.36) / 0.64; w = u > 0.0 ? mix(0.085, one ? 0.95 : 0.5, pow(u, 1.6)) : mix(0.085, 0.15, sqrt(min(1.0, -u * 1.9))); }
    w = mix(w, 0.51, drawn * (one ? 0.0 : 1.0));
    float gather = side / w, n = (type == 2 || drawn > 0.5) ? 9.0 * W : 4.0 + 3.0 * r.y, ph = gather * n * 6.2832 + 1.4 * sin(gather * 9.0 + r.x * 40.0 + y * 1.3) + r.z * 9.0;
    float sl = sin(ph) * 1.1 * fine;
    a = 1.0 - smoothstep(-px, px, (side - w) * W);
    c *= mix(0.72, 0.42 + 0.58 * (0.5 + 0.5 * cos(ph)), fine) * (1.0 - 0.12 * smoothstep(0.75, 1.0, gather));
    sun = clamp((L.z + L.x * sl) / (sqrt(1.0 + sl * sl) * max(L.z, 0.15)), 0.0, 2.2);
    tr = 0.22 * (0.6 + 0.8 * r.w) * (0.75 + 0.5 * (0.5 - 0.5 * cos(ph)) * fine);
    if (tied) { float tie = abs(y - 0.36) * H; if (tie < 0.022 && side < w) { c *= 0.55; } }
    if (fract(r.x * 9.7) < 0.45 && a < 0.99) {
      // nets behind them
      float p2 = q.x * 62.0 + 1.5 * sin(q.x * 17.0 + r.y * 30.0), net = mix(0.6, 0.48 + 0.3 * (0.5 + 0.5 * cos(p2)), fine);
      c = mix(vec3(0.62, 0.62, 0.60) * mix(0.85, 0.7 + 0.3 * (0.5 + 0.5 * cos(p2)), fine), c, a); tr = mix(0.55, tr, a); sun = mix(1.0, sun, a); a = max(a, net);
    }
  } else if (type == 3) {
    // nets over the whole window, or lace over the lower half on a rod
    bool cafe = r.w < 0.35; float edge = H * (cafe ? 0.5 + 0.06 * r.x : 2.0);
    float ph = q.x * (64.0 + 30.0 * r.y) + 1.8 * sin(q.x * 15.0 + r.y * 30.0) + 0.5 * sin(q.y * 2.3), fold = 0.5 + 0.5 * cos(ph);
    vec2 g = q * 11.0; float lace = r.x < 0.5 ? smoothstep(0.35, 0.65, texture(fNoise, g * 0.031 + 0.2).r) * 0.24 + 0.16 * step(0.55, sin(g.x * 9.0) * sin(g.y * 9.0) + 0.5) : 0.1;
    a = mix(0.70, 0.50 + 0.26 * fold + lace * (1.0 - smoothstep(0.004, 0.012, px)), fine) * (1.0 - smoothstep(-px, px, q.y - edge));
    c = mix(vec3(0.66, 0.66, 0.64), vec3(0.60, 0.56, 0.47), step(0.7, k3)) * mix(0.86, 0.68 + 0.32 * fold, fine); tr = 0.6;
    float sl = -sin(ph) * 0.7 * fine; sun = clamp((L.z + L.x * sl) / (sqrt(1.0 + sl * sl) * max(L.z, 0.15)), 0.0, 2.0);
    if (cafe) { float rod = 1.0 - smoothstep(0.006, 0.006 + px, abs(q.y - edge - 0.004)); c = mix(c, vec3(0.3, 0.2, 0.08), rod); a = max(a, rod); }
  } else if (type == 4) {
    // Venetian blinds: wide wooden slats or thin ones, pulled up to any height, not always level
    bool wide = r.y < 0.55; float ps = wide ? 0.047 : 0.024, bottom = r.x < 0.42 ? 0.0 : H * (0.12 + 0.72 * r.x * r.x); bottom = mix(bottom, 0.0, drawn);
    float y0 = bottom + (r.w > 0.82 ? (r.w - 0.91) * 0.7 * (x - 0.5) * step(0.05, bottom) : 0.0), th = r.z < 0.45 ? 1.0 + 0.3 * k3 : 0.15 + 0.7 * k3, sh;
    float yy = q.y - y0, row = floor(yy / ps); yy += (fh2(vec2(row, r.w * 91.0)) - 0.5) * 0.004 + step(0.95, fh2(vec2(row, r.x * 57.0))) * 0.012 * (x - 0.5);
    slats(yy, ps, th, s.y, L, px, a, sh, sun);
    vec3 paint = r.w < 0.62 ? vec3(0.64, 0.63, 0.60) : r.w < 0.74 ? vec3(0.30, 0.17, 0.08) : r.w < 0.88 ? vec3(0.56, 0.52, 0.43) : vec3(0.30, 0.31, 0.32);
    c = paint * sh; tr = 0.10;
    float stack = bottom / H * (wide ? 0.10 : 0.06) + 0.004, st = 1.0 - smoothstep(-px, px, q.y - y0 - stack);
    c = mix(c, paint * (0.6 + 0.25 * step(0.4, fract(q.y / 0.005)) * fine + 0.12 * (1.0 - fine)), st); a = max(a, st); sun = mix(sun, 0.85, st);
    float cord = max(1.0 - smoothstep(0.002, 0.002 + px, abs(q.x - W * 0.16)), 1.0 - smoothstep(0.002, 0.002 + px, abs(q.x - W * 0.84)));
    a = max(a, cord * 0.8); c *= 1.0 - 0.18 * cord;
    a *= smoothstep(-px, px, q.y - y0);
  } else if (type == 5) {
    // roller shade
    float y0 = mix(r.x < 0.2 ? 0.0 : H * (0.22 + 0.66 * r.x), r.w < 0.5 ? 0.02 : H * 0.3, drawn), hem = q.y - y0;
    vec3 k = k3 < 0.36 ? vec3(0.60, 0.58, 0.51) : k3 < 0.60 ? vec3(0.63, 0.63, 0.62) : k3 < 0.74 ? vec3(0.45, 0.37, 0.24) : k3 < 0.84 ? vec3(0.13, 0.18, 0.12) : vec3(0.36, 0.36, 0.36);
    float wave = sin(x * 5.0 + r.y * 9.0 + y * 1.3) * 0.5 + sin(x * 13.0 + r.w * 20.0) * 0.2, sl = cos(x * 5.0 + r.y * 9.0 + y * 1.3) * 0.10 + cos(x * 13.0 + r.w * 20.0) * 0.08;
    a = smoothstep(-px, px, hem); c = k * (0.90 + 0.07 * wave) * (1.0 - 0.22 * (1.0 - smoothstep(0.0, 0.004 + px, abs(hem - 0.028)))) * (0.88 + 0.12 * smoothstep(0.0, 0.03, hem));
    sun = clamp(1.0 + L.x * sl / max(L.z, 0.15), 0.3, 1.8); tr = k3 < 0.84 ? 0.34 : 0.03;
    float ring = 1.0 - smoothstep(0.0015, 0.0015 + px, abs(length(vec2(q.x - W * 0.5, hem + 0.045)) - 0.014)); ring = max(ring, bcov(q.x - W * 0.5, -0.001, 0.001, px) * bcov(hem, -0.032, 0.0, px));
    c = mix(c, vec3(0.5, 0.47, 0.4), ring * step(hem, 0.0)); a = max(a, ring * step(hem, 0.0) * 0.9);
  } else if (type == 6) {
    // plantation shutters, full height or the lower half
    float hh = r.x < 0.55 ? H : H * 0.52, n = W > 1.15 ? 4.0 : 2.0, pw = W / n, lx = abs(fract(q.x / pw) - 0.5) * pw, sh;
    float stile = smoothstep(-px, px, lx - (pw * 0.5 - 0.042)), rail = max(1.0 - smoothstep(-px, px, q.y - 0.07), smoothstep(-px, px, q.y - hh + 0.07)); if (hh > 1.3) rail = max(rail, bcov(q.y, hh * 0.46, hh * 0.46 + 0.07, px));
    slats(q.y, 0.068, 0.35 + 0.75 * k3, s.y, L, px, a, sh, sun);
    float bar = max(stile, rail), gap = 1.0 - smoothstep(0.0015, 0.0015 + px, abs(lx - pw * 0.5)), rod = 1.0 - smoothstep(0.005, 0.005 + px, lx);
    c = mix(vec3(0.66, 0.65, 0.62), vec3(0.42, 0.26, 0.13), step(0.86, r.w)) * mix(mix(sh, 0.95, rod), 0.95 - 0.55 * gap, bar); sun = mix(sun, 1.0, max(bar, rod)); a = max(a, max(bar, rod)); tr = 0.02;
    a *= 1.0 - smoothstep(-px, px, q.y - hh);
  } else if (type == 7) {
    // cellular or Roman shade, some let down from the top as well
    float ps = r.y < 0.6 ? 0.03 : 0.19, y0 = mix(r.x < 0.25 ? 0.0 : H * (0.15 + 0.6 * r.x), 0.0, drawn), y1 = r.w > 0.8 ? H * 0.8 : 9.0, u = fract((q.y - y0) / ps), v = 1.0 - smoothstep(0.2, 0.5, px / ps);
    a = smoothstep(-px, px, q.y - y0) * (1.0 - smoothstep(-px, px, q.y - y1)); c = c * mix(0.86, 0.66 + 0.36 * smoothstep(0.0, 0.75, u) * (1.0 - 0.5 * smoothstep(0.9, 1.0, u)), v); tr = 0.4;
    sun = mix(1.0, clamp(1.0 + (u - 0.45) * 1.2 * L.y / max(L.z, 0.2), 0.3, 1.7), v);
  } else if (type == 8) {
    // a sheet or a flag pinned up, or brown paper
    float n1 = fnoise(q * 0.13 + r.xy * 9.0), n2 = fnoise(q * vec2(0.5, 0.17) + r.zw * 7.0), e = q.y - H * 0.05 * r.x - 0.03 * sin(x * 7.0 + r.y * 20.0);
    a = smoothstep(-px, px, e); c = (r.y < 0.4 ? vec3(0.36, 0.25, 0.14) : c) * (0.62 + 0.55 * n1) ; sun = clamp(0.6 + 0.9 * n2, 0.0, 1.6); tr = 0.2;
  } else if (type == 9) {
    // brown paper on the glass of an empty shop: sheets a metre wide that overlap, held by tape, creased, one end hanging down
    float sx = q.x / 0.93 + r.x * 3.0, i = floor(sx), u = (sx - i) * 0.93, k = fh1(i * 0.37 + r.y), k2 = fh1(i * 0.71 + r.z);
    float crease = abs(fnoise(vec2(q.x * 0.19 + i * 0.3, q.y * 0.11)) - 0.5) * 2.0, wr = fnoise(q * vec2(0.55, 0.31) + i * 0.17), lap = 1.0 - smoothstep(0.012, 0.05, u), low = H * 0.06 * k + 0.02 * sin(u * 9.0 + k * 20.0);
    float hang = k2 > 0.72 ? smoothstep(0.35 * H, 0.0, H - q.y - 0.5 * u) * step(0.3, u) : 0.0;
    a = smoothstep(-px, px, q.y - low) * (1.0 - smoothstep(-0.02, 0.02, hang * 0.6 - 0.25 * (1.0 - u)));
    c = mix(vec3(0.33, 0.235, 0.14), vec3(0.40, 0.30, 0.19), k) * (0.80 + 0.30 * wr) * (1.0 - 0.16 * smoothstep(0.10, 0.0, crease) * fine) * (1.0 - 0.18 * lap);
    float tape = (1.0 - smoothstep(0.024, 0.024 + px, abs(fract(q.y / 0.74 + k) - 0.5) * 0.74)) * (1.0 - smoothstep(0.05, 0.05 + px, u)); c = mix(c, vec3(0.44, 0.36, 0.22), tape * 0.8);
    sun = clamp(0.75 + 0.6 * (wr - 0.5) + 0.3 * crease, 0.0, 1.5); tr = 0.16;
  } else if (type == 10) {
    // or whitened with a rag so that nobody looks in: short strokes one over the other, each its own way
    float arc = 0.0, th = fnoise(q * vec2(0.17, 0.13) + r.zw * 5.0);
    for (int i = 0; i < 8; i++) {
      vec2 g = q * (i < 4 ? 1.5 : 2.3) + r.xy * 7.0 + (i < 4 ? 0.0 : 3.7), b = floor(g - 0.5) + vec2(i & 1, (i >> 1) & 1); float h1 = fh2(b + 0.3), h2 = fh2(b.yx + 7.1), an = (h1 - 0.5) * 2.6, cs = cos(an), sn = sin(an);
      vec2 d = g - b - 0.25 - 0.5 * vec2(h2, fract(h1 * 9.3)), v = vec2(cs * d.x + sn * d.y, cs * d.y - sn * d.x); v.y += (h2 - 0.5) * 0.7 * v.x * v.x;
      float hair = mix(0.5, 0.55 * fnoise(vec2(v.x * 0.25, v.y * 5.0) + h1 * 9.0) + 0.45 * fnoise(vec2(v.x * 0.5, v.y * 15.0) + h2 * 9.0), fine);
      arc += smoothstep(1.0, 0.35, abs(v.x) + 0.3 * hair) * smoothstep(0.52, 0.18, abs(v.y) + 0.1 * hair) * (0.1 + 0.9 * hair) * 0.42;
    }
    arc = min(arc, 1.1);
    a = clamp(0.74 + 0.30 * (th - 0.5) + 0.26 * arc, 0.0, 0.97) * smoothstep(-0.02, 0.05, min(q.x, W - q.x) - 0.05 * arc) * smoothstep(-0.02, 0.06, q.y - 0.05 * th) * smoothstep(0.0, 0.10, H - q.y - 0.12 * arc);
    c = vec3(0.60, 0.60, 0.58) * (0.82 + 0.24 * arc); tr = 0.5;
  }
}

#ifndef FAC_ROOM
// ------------------------------------------------------------------------------------------------ what the glass mirrors

/** Front of a house across the street, x along it and y above the pavement: a bay or not, floors of windows, garage and door, belts and cornice. */
vec3 houseAcross(float x, float y, float top, float side, float soft, vec3 amb, float sun, vec3 lamp) {
  float lot = floor(x / 7.6), u = x - lot * 7.6, hl = fh2(vec2(lot, side)), h1 = fh1(hl * 7.3), h2 = fh1(hl * 3.1), h3 = fh1(hl * 5.7);
  if (h2 < 0.5) u = 7.6 - u;
  vec3 base = (h1 < 0.4 ? vec3(0.5, 0.45, 0.36) : h1 < 0.6 ? vec3(0.36, 0.4, 0.42) : h1 < 0.75 ? vec3(0.45, 0.33, 0.27) : h1 < 0.88 ? vec3(0.3, 0.35, 0.3) : vec3(0.55, 0.54, 0.5)) * (0.55 + 0.6 * fh1(hl * 2.3));
  float fy = (y - 3.1) / 3.2, fl = floor(fy), v = (fy - fl) * 3.2, up = faa(y, 3.1, top - 0.9, soft), bay = step(h3, 0.72) * up;
  // windows: three in the bay, two beside it; without a bay an even row
  float in3 = bay > 0.5 && u < 3.7 ? 1.0 : 0.0, c = in3 > 0.5 ? (u < 1.15 ? 0.78 : u > 2.85 ? 3.22 : 2.0) : bay > 0.5 ? (u < 5.55 ? 4.7 : 6.45) : 1.3 + 1.7 * clamp(floor((u - 0.45) / 1.7), 0.0, 3.0);
  float w = in3 > 0.5 ? (abs(c - 2.0) < 0.1 ? 0.62 : 0.2) : 0.42, q = u - c;
  float win = faa(q, -w, w, soft) * faa(v, 0.75, 2.45, soft) * up, frame = faa(q, -w - 0.14, w + 0.14, soft) * faa(v, 0.62, 2.66, soft) * up, bar = faa(v, 1.55, 1.63, soft);
  float belt = faa(v, 0.0, 0.16, soft) * up, cornice = faa(y, top - 0.8, top - 0.05, soft), under = faa(y, top - 1.25, top - 0.8, soft);
  // street floor: garage below the bay, the door in its recess beside it
  float garage = faa(u, 0.75, 3.25, soft) * faa(y, 0.1, 2.35, soft) * step(0.3, h1), door = faa(u, 5.0, 6.5, soft) * faa(y, 0.3, 2.85, soft);
  vec3 trim = vec3(0.62, 0.60, 0.55), paint = mix(base, trim, max(max(frame, belt), cornice) * 0.8);
  paint = mix(paint, mix(trim, base * 0.6, step(0.5, h3)) * (0.85 + 0.15 * step(0.12, fract(y / 0.56))), garage) * (1.0 - 0.45 * under) * (1.0 - 0.75 * door);
  // the cheeks of a bay turn to and away from the light
  float cheek = in3 * (faa(u, 0.35, 1.2, soft) - faa(u, 2.8, 3.65, soft)) * (h2 < 0.5 ? -1.0 : 1.0);
  vec3 wall = paint * (amb * (0.55 + 0.08 * cheek) + fSunCol.rgb * sun * (1.0 + 0.35 * cheek) + lamp);
  float hw = fh2(vec2(lot * 5.0 + floor(c * 1.3) + side, fl)), glass = win * (1.0 - 0.8 * bar);
  wall = mix(wall, (hw < 0.35 ? vec3(0.40, 0.39, 0.36) * (amb * 0.4 + fSunCol.rgb * sun * 0.8) : amb * 0.07) + amb * 0.05, glass);
  float t = fClock.x < 12.0 ? fClock.x + 24.0 : fClock.x, lit = glass * step(fract(hw * 7.7), t < 22.0 ? 0.42 : t < 24.0 ? 0.25 : 0.06) * fClock.y;
  return wall + vec3(1.0, 0.62, 0.32) * lit * ${f(0.05 * NIGHT.home)} * fClock.z * (0.3 + 1.4 * fh1(hw * 3.3));
}

/** Sun on the street at G: 0 where a house stands in the way, less under a crown. */
float sunOnStreet(vec3 G) {
  if (fSunDir.y < 0.02) return 0.0;
  float hz = max(length(fSunDir.xz), 0.05), el = fSunDir.y / hz, s = 1.0, t = 5.0; vec2 d = fSunDir.xz / hz;
  for (int i = 0; i < 5; i++) {
    vec4 v = textureLod(fSky, cityUv(G.xz + d * t), 0.0); float y = G.y + el * t, hf = v.g - v.b;
    s = min(s, smoothstep(-0.9, 0.9, y - v.r)); if (hf > 0.25) s = min(s, mix(1.0, 0.3, smoothstep(0.5, -0.5, abs(y - v.b) - hf)));
    t *= 1.75;
  }
  return s;
}

/** Colour of the ground w metres from the wall, a along it: pavement in slabs, kerb, gutter, asphalt, and the same again on the other side. */
vec3 streetFloor(float a, float w, float soft) {
  float v = w > 10.5 && w < 21.0 ? 21.0 - w : w, e = soft * 0.7;
  vec2 g = abs(fract(vec2(a, v) / 0.91) - 0.5) * 0.91, id = floor(vec2(a, v) / 0.91);
  float n = fnoise(vec2(a, w) * 0.11), joint = smoothstep(0.455 - 0.012 - e, 0.455 - 0.004 + e, max(g.x, g.y)) * 0.02 / (0.02 + e);
  vec3 slab = vec3(0.27, 0.262, 0.245) * (0.86 + 0.2 * fh2(id + 7.0) + 0.3 * (n - 0.5)) * (1.0 - 0.6 * joint), road = vec3(0.088, 0.087, 0.085) * (0.8 + 0.5 * n) * (1.0 - 0.35 * faa(v, 5.2, 6.4, 0.5));
  vec3 c = mix(slab, vec3(0.33, 0.32, 0.30), smoothstep(4.3 - e, 4.3 + e, v));
  c = mix(c, vec3(0.17, 0.165, 0.155), smoothstep(4.46 - e, 4.46 + e, v)); return mix(c, road, smoothstep(4.9 - e, 4.9 + e, v));
}

/** One car of a parked row, seen from the side: a along the row, y above the street. rgb: its colour with its shading, a: share covered. */
vec4 parkedCar(float a, float y, float row, float soft, vec3 amb, vec3 sun) {
  float i = floor(a / 5.8), h = fh2(vec2(i, row)), k = fh1(h * 9.1), u = a - (i + 0.5) * 5.8 - (k - 0.5) * 0.5; if (h < 0.2 || y > 2.0) return vec4(0.0);
  if (fh1(h * 3.7) < 0.5) u = -u;
  bool tall = fh1(h * 5.3) > 0.6; float half_ = 2.05 + 0.35 * k, top = tall ? 1.72 : 1.42, belt = tall ? 1.02 : 0.88, r = clamp((y - belt) / (top - belt), 0.0, 1.0);
  vec2 cab = tall ? vec2(-half_ * mix(0.99, 0.90, r), half_ * mix(0.62, 0.40, r)) : vec2(-half_ * mix(0.88, 0.52, r), half_ * mix(0.55, 0.20, r));
  float nose = half_ - 0.22 * pow(clamp(abs(y - 0.55) / 0.36, 0.0, 1.0), 3.0), body = faa(u, -nose, nose, soft) * faa(y, 0.24, belt - 0.05 * smoothstep(0.4, 1.0, u / half_), soft);
  float cabin = faa(u, cab.x, cab.y, soft) * faa(y, belt - 0.05, top, soft), glass = faa(u, cab.x + 0.16, cab.y - 0.16, soft) * faa(y, belt + 0.03, top - 0.1, soft) * (1.0 - 0.9 * faa(u, -0.42, -0.32, soft));
  vec2 q = vec2(abs(u) - half_ * 0.62, y - 0.32); float wh = length(q), wheel = 1.0 - smoothstep(0.33 - soft, 0.33 + soft, wh), rim = 1.0 - smoothstep(0.21 - soft, 0.21 + soft, wh);
  float c = fh1(h * 7.9); vec3 paint = c < 0.22 ? vec3(0.46, 0.46, 0.45) : c < 0.42 ? vec3(0.012) : c < 0.56 ? vec3(0.19, 0.20, 0.21) : c < 0.72 ? vec3(0.055, 0.058, 0.062) : c < 0.82 ? vec3(0.018, 0.045, 0.13) : c < 0.90 ? vec3(0.23, 0.014, 0.012) : c < 0.95 ? vec3(0.02, 0.06, 0.045) : vec3(0.22, 0.16, 0.09);
  // the shoulder shows the sky, the sills the street
  float seam = 1.0 - 0.55 * smoothstep(0.022 + soft, 0.004, min(abs(u - half_ * 0.36), abs(u + 0.37))) * step(y, belt), wide = 0.60 + 0.40 * smoothstep(0.30, 0.66, y) - 0.22 * smoothstep(0.07, 0.0, abs(y - 0.60));
  vec3 col = paint * (amb * (0.22 + 0.35 * smoothstep(0.3, 0.9, y)) + sun * 0.8 * wide) * seam + amb * mix(0.008, 0.07, smoothstep(0.62, 0.86, y));
  // glass is dark, with a pale streak of sky along its upper edge
  col = mix(col, amb * (0.018 + 0.07 * r * r) + sun * 0.012, glass); col = mix(col, vec3(0.010) * amb, wheel); col = mix(col, vec3(0.16) * (amb * 0.4 + sun * 0.7), rim * wheel * (0.55 + 0.45 * step(0.5, fract(atan(q.y, q.x) * 0.7958))));
  float under = faa(u, -half_ * 0.95, half_ * 0.95, 0.1 + soft) * (1.0 - smoothstep(0.24 - soft, 0.24 + soft, y)) * (1.0 - wheel);
  return vec4(mix(col, amb * 0.008, under), max(max(max(body, cabin), wheel), under));
}

/** Where to ask the map for the height of a roof: it stays level across nearly all of a cell and changes between two, or the gap between two houses opens like a V and roofs of different height melt into each other. */
vec2 roofUv(vec2 p) { vec2 z = vec2(textureSize(fSky, 0)), q = cityUv(p) * z - 0.5, i = floor(q); return (i + 0.5 + smoothstep(0.38, 0.62, q - i)) / z; }

/** Houses, trees, parked cars and ground along the ray R. rgb: their light times their share, a: share of the sky left. */
vec4 mirrorCity(vec3 P, vec3 N, vec3 R, vec3 amb, float dist) {
  if (cityLamp.w < 0.5 || fSunCol.w < 0.5) return vec4(0.0, 0.0, 0.0, 1.0);
  float hz = length(R.xz);
  if (hz < 0.03) return vec4(0.0, 0.0, 0.0, 1.0);
  vec2 d = R.xz / hz; float m = R.y / hz, off = max(dot(normalize(N.xz + 1e-5), d), 0.12);
  int n = dist < 45.0 ? 17 : dist < 120.0 ? 12 : dist < 350.0 ? 8 : 5;
  float t0 = min(3.4 / off, 12.0), t = t0, q = pow(170.0 / t0, 1.0 / float(n - 1)), best = 1e3, tp = t0 * 0.6, yp = P.y + m * tp, b = 0.0, left = 1.0, px = 0.004 + dist * 0.00012;
  vec3 col = vec3(0.0); bool floor_ = false, away = false; vec4 s = textureLod(fSky, cityUv(P.xz + d), 0.0), w = s;
  // the last step that was still above the ground, and how high the ground was there
  float tl = 0.0, low = s.a;
  vec2 T = vec2(-N.z, N.x);
  for (int i = 0; i < n; i++) {
    vec2 p = P.xz + d * t; float y = P.y + m * t;
    s = textureLod(fSky, cityUv(p), 0.0);
    if (y < s.a) { floor_ = true; break; }
    tl = t; low = s.a;
    // a crown: a flattened ball whose edge is leaves
    float half_ = s.g - s.b;
    if (half_ > 0.25 && left > 0.05) {
      // boughs, sprays and leaves, smooth where a pixel is as wide as they are; between them the sky. Every step of the march has its own, and none where the crown gets thin at its
      // rim: with the crown's height in the noise they ran down in streaks, and ended in a straight cut at the edge of a cell of the map
      vec2 lv = vec2(dot(p, T), y) + float(i) * vec2(1.7, 3.1); float lod = 10.0 + log2(px * t); vec2 n1 = textureLod(fNoise, lv * 0.19, lod - 2.4).rg, n2 = textureLod(fNoise, lv * 0.83 + 3.7, lod - 0.3).rg; float n3 = textureLod(fNoise, lv * 2.9 + 1.7, lod + 1.5).g - 0.46;
      float e = min(half_ - abs(y - s.b), 1.8) / 1.8, lf = (n1.x - 0.5) * 2.3 + (n2.y - 0.46) * 1.1 + n3 * 0.8, soft_ = 0.06 + min(px * t, 0.2);
      float k = smoothstep(0.4 - soft_, 0.4 + soft_, e * 0.55 + lf * 1.5 + 0.13 - (1.0 - smoothstep(0.2, 0.9, half_)) * 1.4) * 0.96, hf = clamp((y - s.b) / half_ * 0.5 + 0.5, 0.0, 1.0), sunny = smoothstep(0.35, 0.75, 0.5 + (n1.y - 0.46) * 1.5 + (n2.x - 0.5) * 1.5 + (hf - 0.5) * 0.5);
      col += left * k * mix(vec3(0.034, 0.052, 0.018), vec3(0.075, 0.105, 0.034), clamp(n2.x * 2.0 - 0.5, 0.0, 1.0)) * (0.25 + 1.2 * n2.y + 1.1 * n3) * (amb * (0.3 + 0.7 * hf) + fSunCol.rgb * (0.05 + 0.95 * sunny)); left *= 1.0 - k;
    }
    // the map's own house reaches up to 3.5 m into the street: nothing counts before the ray has left it, or has gone where it must have
    if (s.r <= s.a + 2.0) away = true;
    else if ((away || t * off > 5.0) && min(y, yp) < s.r + 2.5) {
      // a house since the last step. Its wall stands where the map is half way up, so that it is a plane however high the ray meets it
      float lo = tp, hi = t, hm; vec4 r = textureLod(fSky, roofUv(p), 0.0), r2 = textureLod(fSky, roofUv(p + d * 2.5), 0.0); if (r2.r > r.r) r = r2;
      hm = (r.r - r.a) * 0.5;
      float under = -1.0, over = 1.0;
      for (int j = 0; j < 6; j++) { float c = (lo + hi) * 0.5; vec4 v = textureLod(fSky, cityUv(P.xz + d * c), 0.0); float o = v.r - v.a - hm; if (o > 0.0) { hi = c; over = o; } else { lo = c; under = o; } }
      hi = mix(lo, hi, clamp(under / (under - over), 0.0, 1.0));   // or the wall jumps by a hand from pixel to pixel
      // over the wall, but not over a higher part further back
      float c = (P.y + m * hi - r.r) / hi; if (c > px && y < s.r) { hi = t; c = (y - s.r) / t; r = s; }
      if (c < best) { best = c; b = hi; w = r; if (c < -px) break; }
    }
    tp = t; yp = y; t *= q;
  }
  float house = floor_ ? 0.0 : 1.0 - smoothstep(-px, px, best), across_ = max(dot(normalize(N.xz + 1e-5), d), 0.02), a0 = dot(P.xz, T), a1 = dot(d, T), blurK = 0.0035 + dist * 0.00005;
  if (floor_) {
    // where the ray meets the ground, which slopes: at the step behind it the ground is higher or lower, and the street would jump with every step of the march
    float lo = 0.0, hi = t, above = max(P.y - low, 0.05), below = P.y + m * t - s.a;
    if (tl > 0.0) { lo = tl; above = max(P.y + m * tl - low, 1e-3); }
    for (int j = 0; j < 4; j++) { t = mix(lo, hi, clamp(above / (above - below), 0.02, 0.98)); s = textureLod(fSky, cityUv(P.xz + d * t), 0.0); float o = P.y + m * t - s.a; if (o > 0.0) { lo = t; above = o; } else { hi = t; below = o; } }
    t = max(t, 0.3);
  }
  float end = floor_ ? t : house > 0.5 ? b : 1e3;
  if (dist < 110.0 && left > 0.05) {
    // cars at both kerbs, if there is a street
    vec4 g1 = textureLod(fSky, cityUv(P.xz + N.xz * 8.0), 0.0);
    if (g1.r - g1.a < 1.5) for (int j = 0; j < 2; j++) {
      float w = j == 0 ? 4.75 : 14.45, tc = w / across_, y = P.y + m * tc - g1.a, tb = (w + 1.75) / across_, y2 = P.y + m * tb - g1.a;
      if (tc > end + 0.5 || tc > 90.0 || min(y, y2) > 1.9 || max(y, y2) < 0.0) continue;
      vec2 at = P.xz + d * tc; vec4 gc = textureLod(fSky, cityUv(at), 0.0); if (gc.r - gc.a > 1.5) continue;
      y += g1.a - gc.a; y2 += g1.a - gc.a;
      float row = float(j) + floor(dot(P.xz, N.xz) / 25.0) * 2.0, soft = 0.028 + tc * blurK * 1.5, lit = sunOnStreet(vec3(at.x, gc.a + 0.8, at.y));
      vec3 lamp = fClock.y > 0.02 ? lampLight(vec3(at.x, gc.a + 0.8, at.y), vec3(0.0, 1.0, 0.0)) * 0.6 : vec3(0.0);
      vec4 car = parkedCar(a0 + a1 * tc, y, row, soft, amb, fSunCol.rgb * max(dot(-N, fSunDir.xyz), 0.0) * lit + lamp);
      if (car.a < 0.98 && m < 0.0) { vec4 lid = parkedCar(a0 + a1 * tb, y2, row, soft, amb * 1.6, fSunCol.rgb * max(fSunDir.y, 0.0) * lit + lamp); lid.a *= smoothstep(0.62, 0.74, y); car = vec4(mix(lid.rgb, car.rgb, car.a), max(car.a, lid.a)); }
      col += left * car.a * car.rgb; left *= 1.0 - car.a;
    }
  }
  if (floor_) {
    vec3 G = vec3(P.x + d.x * t, s.a, P.z + d.y * t), g = streetFloor(a0 + a1 * t, t * across_, 0.01 + t * blurK / max(-m, 0.05) * 0.5) * (amb * 0.85 + fSunCol.rgb * max(fSunDir.y, 0.0) * (left > 0.03 ? sunOnStreet(G) : 0.0) + (fClock.y > 0.02 ? lampLight(G, vec3(0.0, 1.0, 0.0)) : vec3(0.0)));
    return vec4(col + left * g, 0.0);
  }
  if (!floor_ && best < 0.3 && left > 0.01) {
    // houses run along our street or across it, whichever way the roofs drop here: else windows on a side wall smear into bows
    vec2 p = P.xz + d * b, G = vec2(textureLod(fSky, cityUv(p + T * 2.5), 0.0).r - textureLod(fSky, cityUv(p - T * 2.5), 0.0).r, textureLod(fSky, cityUv(p + N.xz * 2.5), 0.0).r - textureLod(fSky, cityUv(p - N.xz * 2.5), 0.0).r);
    bool across = abs(G.x) > abs(G.y) * 1.5; vec2 W = across ? N.xz : T; vec3 wn = across ? vec3(T.x, 0.0, T.y) * -sign(dot(d, T)) : -N;
    // the map's cells melt the roofs of neighbours into one curve: each house has one height, that of its middle
    float at = dot(p, W), y = P.y + m * b; vec2 mid = p + W * ((floor(at / 7.6) + 0.5) * 7.6 - at) - wn.xz * 4.0;
    float foot = textureLod(fSky, cityUv(p), 0.0).a, H = textureLod(fSky, cityUv(mid), 0.0).r; if (H - foot < 3.0 || (best < -px && y > H)) H = w.r;   // a ray that met a higher part than the middle has not gone over the house: on a hill the sky stood in holes there
    house = 1.0 - smoothstep(-px, px, (y - H) / b);
    float own = textureLod(fSky, cityUv(P.xz - N.xz * 3.0), 0.0).r, el = fSunDir.y / max(length(fSunDir.xz), 0.05);
    float sun = max(dot(wn, fSunDir.xyz), 0.0) * smoothstep(-2.5, 2.5, y - own + b * off * max(el, 0.0));
    col += left * house * houseAcross(at, y - foot, max(H, y) - foot, floor(dot(p, vec2(-W.y, W.x)) / 30.0), 0.03 + b * (0.004 + dist * 0.00005), amb, sun, fClock.y > 0.02 ? lampLight(vec3(p.x, y, p.y), wn) : vec3(0.0));
    left *= 1.0 - house;
  }
  return vec4(col, left);
}

#endif

// ------------------------------------------------------------------------------------------------ the window

#ifdef FAC_ROOM
#define F_ROOM(at, g, lod) (fDeep > 0.5 ? fshell(vec3(at, base), g, lod) : froom(vec3(at, base + (g)), lod, sat))
#else
#define F_ROOM(at, g, lod) froom(vec3(at, base + (g)), lod, sat)
#endif
void windowSurface(vec3 P, vec3 N, vec3 V, vec3 T, vec3 B, float dist) {
  int layer = int(vFid.x), kb = int(vFid.z), k = kb & 15, use = int(vFwin2.w);
  bool arch = (kb & 16) != 0, sparse = (kb & 32) != 0, bare = (kb & 64) != 0;
  vec2 cell = vFwin.xy * vec2(0.05, 0.025), op = vFwin.zw * 0.025;
  float sill = vFwin2.x * 0.025, cas = vFwin2.y * 0.005, rev = vFwin2.z * 0.005, sd = vFid.y;
  // shop panes tell where they stand in the one room behind them instead (shopPlan, parts.ts), also how deep and at which angle to the street
  float shopAt = 0.0, shopW = 0.0, ps = 0.0, deep = 0.16, ca0 = 1.0, sa0 = 0.0; bool shop = use == ${USE.shop};
  if (shop) {
    shopAt = (vFwin2.y - 128.0) * 0.1; shopW = vFwin2.z * 0.1; cas = 0.0; rev = 0.0; ps = vFwin2.y * 0.71;
    if (bare) { float a = (vFid.x - 128.0) * 0.0123685; ca0 = cos(a); sa0 = sin(a); deep = vFtrim.a * 0.02; }
  }
  vec2 fw = max(fwidth(vFuv), vec2(1e-4)) * 1.1;
  vec2 id = floor(vFuv / cell), p = vFuv - id * cell, o = vec2((cell.x - op.x) * 0.5, sill), q = p - o;
  vec4 h, hr, hf; windowKeys(id, cell.x, sd, h, hr, hf);
  // the light of a shop hangs on one byte only, so that whoever places things in it can work it out, too (shopLight.ts)
  if (shop) hf = fract(sd * vec4(0.618034, 0.754878, 0.569840, 0.819173)), hr = hf.wxyz;
  float open = bcov(q.x, 0.0, op.x, fw.x) * bcov(q.y, 0.0, op.y, fw.y), trim = open;
  if (cas > 0.0) trim = bcov(q.x, -cas, op.x + cas, fw.x) * bcov(q.y, -cas * 0.8, op.y + cas * 1.5, fw.y);
  if (arch) {
    float r = op.x * 0.5; vec2 c = q - vec2(r, op.y - r);
    if (c.y > 0.0) { float a = length(c); open *= clamp((r - a) / fw.x + 0.5, 0.0, 1.0); trim *= clamp((r + cas - a) / fw.x + 0.5, 0.0, 1.0); }
  }
  bool none = sparse && h.x < 0.22;   // a cell of a side wall that has no window
  if (none) { open = 0.0; trim = 0.0; }
  if (shop && bare) open = trim = 1.0;   // glass to its edges, also below the riser of the windows beside it: a door

  // wall around the window
  vec3 c = vec3(0.0); vec2 n = vec2(0.0); float r = 0.8, ao = vFtint.a, glass = 0.0; vec3 emit = vec3(0.0), nw = N; float f0 = 1.0;
  vec3 tint = flin(vFtint.rgb), trimC = flin(vFtrim.rgb) * 0.75;
  bool curtain = k == ${SASH.curtain};
  if (trim < 0.999) {
    if (curtain) {
      // opaque spandrel glass between the floors
      c = tint * 0.55; r = 0.09; f0 = 2.6; glass = 0.55;
    } else wallSurf(layer, vFuv, tint, P, dist, c, n, r);
    if (cas == 0.0 && !curtain && !none) ao *= 1.0 - 0.35 * bcov(q.x, -0.05, op.x + 0.05, fw.x) * smoothstep(-0.7, 0.0, q.y) * step(q.y, 0.0);
    nw = normalize(N * sqrt(max(0.0, 1.0 - dot(n, n))) + T * n.x + B * n.y);
  }
  if (trim > 0.001 && cas > 0.0 && open < 0.999) {
    c = mix(c, trimC * (0.93 + 0.07 * step(q.y, op.y)), trim); r = mix(r, 0.5, trim);
    float hx = smoothstep(cas * 0.35, 0.0, min(q.x + cas, op.x + cas - q.x)) * trim;
    nw = normalize(mix(nw, N, trim) + T * hx * 0.5 * sign(q.x - op.x * 0.5));
  }
  if (open > 0.001) {
    float dz = max(dot(V, N), 0.1);
    vec2 s = vec2(-dot(V, T), -dot(V, B)) / dz;
    vec3 L = vec3(dot(fSunDir.xyz, T), dot(fSunDir.xyz, B), dot(fSunDir.xyz, N)); vec2 ls = L.xy / max(L.z, 0.03);
    vec4 A = F_SA[k], Bk = F_SB[k];
    vec3 wc = vec3(0.0), we = vec3(0.0), wn = N; float wr = 0.5, wao = 1.0, wg = 0.0, wf = 1.0, ws = 1.0;
    vec2 q1 = q + s * rev;
    bool side = rev > 0.0 && (q1.x < 0.0 || q1.x > op.x || q1.y < 0.0 || q1.y > op.y);
    if (side) {
      // the ray meets the reveal before the sash
      vec2 lim = vec2(s.x > 0.0 ? (op.x - q.x) / s.x : s.x < 0.0 ? -q.x / s.x : 1e3, s.y > 0.0 ? (op.y - q.y) / s.y : s.y < 0.0 ? -q.y / s.y : 1e3);
      float z = min(lim.x, lim.y) / rev;
      wn = lim.x < lim.y ? -T * sign(s.x) : -B * sign(s.y);
      wc = (cas > 0.0 ? trimC : tint) * 0.95; wao = mix(0.95, 0.6, z); wr = 0.6;
      if (cas == 0.0 && !curtain) { vec3 c2; vec2 n2; wallSurf(layer, vFuv, tint, P, dist, c2, n2, wr); wc = c2; }
    } else {
      bool top = q1.y > Bk.x * op.y;
      vec2 q2 = q1 + s * (top ? 0.0 : Bk.w), e, pid, e2, pid2;
      float g = bare ? 1.0 : panes(q2, op, A, Bk, top, fw, e, pid);
      vec2 q3 = q2 + s * 0.022;
      float g2 = panes(q3, op, A, Bk, top, fw, e2, pid2);
      if (bare) { g2 = 1.0; pid2 = vec2(0.0); }   // one pane
      vec3 sash = curtain ? trimC : F_SASH[int(vFtrim.a)] * 0.8;
      vec3 gn = N; float old = 0.0;
      #ifndef FAC_ROOM
      // ---- glass: each sash hangs a little differently, old panes are drawn glass with long waves, new ones bulge
      old = (k >= 1 && k <= 3) || k == 6 || k == 12 ? 1.0 : 0.3; float half1 = top && !bare && k > 0 && k < 7 ? 1.0 : 0.0, nearK = 1.0 - smoothstep(40.0, 160.0, dist);
      vec2 tl = (vec2(fh3(vec3(id * 3.0 + half1, sd + ps + 5.0) + vFhome.x * 41.0), fh3(vec3(id * 3.0 + half1 + 9.0, sd + ps + 8.0) + vFhome.x * 23.0)) - 0.5) * vec2(0.020, 0.026) * (0.4 + 0.6 * old);
      tl += (vec2(fh3(vec3(id * 3.0 + pid2, sd + 5.0)), fh3(vec3(id * 3.0 + pid2 + 9.0, sd + 8.0))) - 0.5) * 0.008;
      if (old > 0.5) tl += ((texture(fNoise, q3 * vec2(0.31, 0.07) + h.xy * 7.0).rg - 0.5) * vec2(0.014, 0.006) + (texture(fNoise, q3 * vec2(1.3, 0.3) + h.zw * 5.0).rg - 0.5) * vec2(0.0032, 0.0014)) * nearK * (h.w < 0.2 ? 2.2 : 0.55 + h.w);
      else tl += (q3 / op - 0.5) * 0.010 * nearK;
      // one in nine stands ajar or was hung badly and mirrors another part of the sky; insect screens dull the lower half of some
      if (h.z < 0.11 && !curtain && !shop) tl += (vec2(h.y, h.w) - 0.5) * vec2(0.10, 0.16);
      gn = normalize(N + T * tl.x + B * tl.y);
      #endif
      float screen = use == ${USE.home} && fract(h.y * 5.71) < 0.2 ? 1.0 - smoothstep(-fw.y, fw.y, q1.y - (h.x < 0.7 && Bk.x > 0.05 ? Bk.x : 1.0) * op.y) : 0.0;
      // ---- room
      bool hotel = use == ${USE.hotel}, home = use == ${USE.home} || hotel, off = use == ${USE.office}, big = shop || use == ${USE.lobby};
      vec3 in_ = vec3(0.0), sunIn = vec3(0.0), ga = vec3(0.0); vec2 qc = q3 + s * 0.085;
      float ca = 0.0, ctr, csun = 1.0, shy = 1.0, shx = 1.0; ws = 1.0; int type = 0;
      #ifndef FAC_PANE
      // the room of a shop stands square to the street, whatever way the pane is turned: T0, N0 are its axes, s0 the ray in them
      vec3 T0 = T, N0 = N, L0 = L; vec2 s0 = s, ls0 = ls; float z0 = 0.0, dz0 = dz, from = p.x - cell.x * 0.5;
      if (shop) {
        T0 = T * ca0 + N * sa0; N0 = N * ca0 - T * sa0; dz0 = max(dot(V, N0), 0.06); s0 = vec2(-dot(V, T0), -dot(V, B)) / dz0;
        L0 = vec3(dot(fSunDir.xyz, T0), L.y, dot(fSunDir.xyz, N0)); ls0 = L0.xy / max(L0.z, 0.03); z0 = max(deep + from * sa0, 0.0);
      }
      float RW = shopW > 0.0 ? max(shopW, 3.0) : max(cell.x, big ? 4.8 : off ? 3.2 : 3.1), RH = big ? max(sill + op.y + 0.35, 3.0) : max(sill + op.y + 0.25, 2.6), RD = big ? 6.0 : off ? 6.5 : 4.2;
      vec2 pr = shop ? vec2(shopAt + from * ca0, p.y) : vec2(from + (hr.y - 0.5) * max(0.0, RW - op.x) * 0.7, p.y) + s * (rev + 0.03);
      vec2 tz = vec2(((s0.x > 0.0 ? RW : -RW) * 0.5 - pr.x) / (abs(s0.x) < 1e-3 ? 1e-3 : s0.x), ((s0.y > 0.0 ? RH : 0.0) - pr.y) / (abs(s0.y) < 1e-3 ? (s0.y < 0.0 ? -1e-3 : 1e-3) : s0.y));
      float z = clamp(min(min(abs(tz.x), abs(tz.y)), RD - z0), 0.0, RD), d = (z + z0) / RD;
      vec2 hit = pr + s0 * z; float flip = hr.z > 0.5 ? 1.0 : -1.0;
      vec2 ruv = clamp(vec2(hit.x / (RW * 0.5) * flip, hit.y / RH * 2.0 - 1.0) / (1.0 + d) * 0.5 + 0.5, 0.004, 0.996);
      vec2 buv = clamp(vec2(pr.x / (RW * 0.5) * flip, pr.y / RH * 2.0 - 1.0) / 1.45 * 0.5 + 0.5, 0.02, 0.98);
      float room = hotel ? (hr.x < 0.8 ? 2.0 : 0.0) : home ? floor(hr.x * ${f(HOME_ROOMS - 0.01)}) : 0.0, rest = off ? floor(hr.x * 3.99) : 7.0;
      if (use == ${USE.service}) room = 10.0;
      if (shop) room = shopKind(sd);
      float base = home || use == ${USE.service} ? room * 5.0 : shop ? (room < 3.0 ? ${f(HOME_ROOMS * 5 + 8)} + room * 2.0 : ${f(MORE_SHOPS)} + (room - 3.0) * 2.0) : ${f(HOME_ROOMS * 5)} + rest * 2.0;
      if (room > 10.5 && shop) base = ${f(HALL_ROOMS)} + (sd - ${f(HALL)}) * 2.0;
      else if (shop) { int k = int(room), what = clamp(int(floor((sd - room * 23.0 - 3.0) * 0.2)), 0, 3); if (F_LOOKS[k * 4 + what] >= 0.0) base = ${f(MORE_ROOMS)} + F_LOOKS[k * 4 + what] * 2.0; }
      float lod = log2(max(max(fw.x, fw.y) / RW * 512.0, 1.0)), sat = home ? 0.45 + 0.4 * hf.y : 1.0;
      bool thing = false; float edge = 1.0;
      #ifdef FAC_ROOM
      if (shop && fDeep > 0.5) {
        // what is on the walls of the bare room has a place there: the ray goes along the picture until it is behind something, no further than that is thick
        base = base > ${f(MORE_SHOPS - 0.5)} ? 3.0 + (base - ${f(MORE_SHOPS)}) * 0.5 : (base - ${f(HOME_ROOMS * 5 + 8)}) * 0.5; lod = log2(max(max(fw.x, fw.y) / RW * float(textureSize(fRooms, 0).x), 1.0));
        float deepAt = floor(base + 0.5); vec2 k0 = vec2(2.0 * flip / RW, 2.0 / RH), X0 = pr * k0 - vec2(0.0, 1.0), X1 = hit * k0 - vec2(0.0, 1.0);
        float w0 = 1.0 + z0 / RD, w1 = 1.0 + d, was = 0.0; vec2 c0 = X0 / w0, c5 = X1 / w1, at5;
        float n5 = clamp(ceil(length((c5 - c0) * vec2(256.0, 256.0 * RH / RW)) / 5.0), 3.0, 40.0), jit = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))) + fClock.w * 23.0); bool past = false;
        bool close = lod < 0.8;
        for (float i = 0.0; i < n5; i++) {
          float t5 = (i + jit) / n5, a5 = t5 * w0 / (w1 * (1.0 - t5) + t5 * w0), far; at5 = close ? roomEdge(mix(c0, c5, t5), deepAt) : roomFar(mix(c0, c5, t5), deepAt); far = mix(w0, w1, a5) - 1.0 - at5.x;
          if (far < 0.003) { past = false; was = t5; continue; }
          if (!past) {
            float lo = was, hi = t5;
            for (int j = 0; j < 5; j++) { t5 = (lo + hi) * 0.5; a5 = t5 * w0 / (w1 * (1.0 - t5) + t5 * w0); far = mix(w0, w1, a5) - 1.0 - (close ? roomEdge(mix(c0, c5, t5), deepAt) : roomFar(mix(c0, c5, t5), deepAt)).x; if (far < 0.003) lo = t5; else hi = t5; }
            t5 = hi; a5 = t5 * w0 / (w1 * (1.0 - t5) + t5 * w0); at5 = close ? roomEdge(mix(c0, c5, t5), deepAt) : roomFar(mix(c0, c5, t5), deepAt); far = mix(w0, w1, a5) - 1.0 - at5.x;
          }
          if (far < max(at5.y, 0.006)) { thing = true; edge = 1.0 - 0.4 * smoothstep(0.008, 0.03, far); z *= a5; hit = pr + s0 * z; d = (z + z0) / RD; ruv = clamp(mix(c0, c5, t5) * 0.5 + 0.5, 0.004, 0.996); break; }
          past = true;
        }
      }
      #endif
      int g1, gb; vec3 c1, cb; roomLamps(use, hr, hf, room, g1, c1, gb, cb);
      if (shop) c1 += leftOn(room, hf, vec2(hit.x, z + z0), RW);
      float hue = shopW > 0.0 ? hf.w : h.w; vec3 wall_ = mix(vec3(1.0), vec3(0.78 + 0.34 * hue, 0.96, 1.16 - 0.34 * hue), 0.6);   // the paint of this room
      // ---- things that hang behind the glass, a hand's breadth away
      vec4 hc = h; float px = max(fw.x, fw.y);
      if (home) {
        // more than half of a flat's windows are dressed alike
        float w = h.x < 0.55 ? fract(hf.w * 3.7) : fract(h.x * 7.31);
        if (h.x < 0.55) hc = vec4(h.x / 0.55, fract(hf.xy * 5.3), h.w);
        type = w < 0.13 ? 0 : w < 0.33 ? 1 : w < 0.39 ? 2 : w < 0.54 ? 3 : w < 0.73 ? 4 : w < 0.86 ? 5 : w < 0.93 ? 6 : w < 0.985 ? 7 : 8;
        // guests find nets and heavy drapes, the same behind every window
        if (hotel) { type = h.x < 0.62 ? 3 : h.x < 0.90 ? 1 : h.x < 0.96 ? 2 : 0; hc = vec4(0.3 + 0.6 * h.y, 0.5, vFhome.x, 0.6 + 0.35 * h.z); }
      } else if (off) { if (hr.y < 0.6) { type = 4; hc.y = 0.9; hc.x = 0.42 + 0.58 * h.x; hc.w = 0.5; } }
      else if (shop && room == 10.0) { type = hf.x < 0.55 ? 9 : 10; hc = vec4(hf.xy, hf.z, h.w); }
      vec3 cc; covering(type, qc, op, hc, s, L, px, ca, cc, ctr, csun);
      if (use == ${USE.church}) { ca = 0.96; vec2 gq = floor(qc * vec2(9.0, 7.0)); cc = 0.35 * mix(vec3(0.75, 0.2, 0.12), mix(vec3(0.1, 0.25, 0.75), vec3(0.8, 0.62, 0.15), fh2(gq + 3.0)), fh2(gq)); ctr = 0.5; csun = 1.0; }
      // ---- the light in the room: day, a patch of sun, lamps
      vec3 blur = vec3(0.0), out_ = vec3(0.95, 1.0, 1.05) * fSunDir.w * (big ? 0.8 : 1.15);
      float sunny = max(L0.z, 0.0);
      // after dark the street's lamps shine in
      if (fClock.y > 0.02 && dist < 140.0) out_ += lampLight(P, N) * 0.55;
      if (fClock.y < 0.995 || dist < 140.0) {
        float dl = ca > 0.98 ? max(lod, 4.0) : lod; vec3 rd = F_ROOM(ruv, 0.0, dl) * 0.4 * wall_ * edge;
        in_ += rd * (use == ${USE.service} ? 0.5 : 1.0) * (out_ + fSunCol.rgb * sunny * 0.10);
        if (sunny > 0.03 && ca < 0.98) {
          vec2 w = hit - pr + q1 + ls * (z + rev); vec2 pen = vec2(0.012 + 0.009 * z);
          // in a shop it comes through the whole front, not only through the pane one looks through
          if (shop) w = hit + ls0 * (z + z0);
          float in1 = shop ? bcov(w.x, 0.1 - RW * 0.5, RW * 0.5 - 0.1, pen.x + 0.02) * bcov(w.y, sill, sill + op.y, pen.y + 0.02) : bcov(w.x, 0.0, op.x, pen.x + 0.02) * bcov(w.y, 0.0, op.y, pen.y + 0.02) * (Bk.x > 0.05 && Bk.x < 0.95 ? 1.0 - bcov(w.y, Bk.x * op.y - 0.025, Bk.x * op.y + 0.025, pen.y) : 1.0);
          if (in1 > 0.01) {
            vec3 al = rd / max(F_ROOM(ruv, 0.0, 6.0) * 0.4 * wall_, vec3(0.004));
            float cosf = thing ? 0.6 * max(L0.z, L.y) : z > RD - z0 - 0.01 ? L0.z : abs(tz.x) < abs(tz.y) ? abs(L0.x) : (s0.y < 0.0 ? max(L.y, 0.0) : 0.0);
            sunIn = clamp(al, 0.2, 2.2) * vec3(0.36, 0.31, 0.25) * fSunCol.rgb * cosf * in1 * 0.75;
          }
        }
      }
      if (dot(c1 + cb, vec3(1.0)) > 0.0) {
        vec3 y1 = c1 * 4.0 * wall_ * edge, y2 = cb * 4.0 * wall_;
        // a screen stands low and to one side of the room: a curtain before it is bright down there and fades upwards
        float side_ = qc.x / op.x - 0.25 - 0.5 * hr.y, flick = 1.9 * exp(-1.9 * max(qc.y / op.y - 0.12, 0.0) - 1.4 * side_ * side_);
        if (ca < 0.98) { in_ += F_ROOM(ruv, float(g1), lod) * y1; if (gb > 0) in_ += F_ROOM(ruv, float(gb), lod) * y2; }
        if (ca > 0.02 || home) { blur = F_ROOM(buv, float(g1), 5.2) * y1; if (g1 == 3) blur *= flick; if (gb > 0) blur += F_ROOM(buv, float(gb), 5.2) * y2 * (gb == 3 ? flick : 1.0); }
      }
      in_ = mix(in_, cc * blur * ctr * 2.2, ca); sunIn *= 1.0 - ca;
      ga = cc * ca * 0.80; ws = mix(1.0, csun, ca);
      // ---- on the sill, in front of the curtain
      if (home && !hotel && dist < 90.0 && fract(h.y * 11.3) < 0.42 && type != 6) {
        vec2 qo = q3 + s * 0.05; float two = op.x > 1.3 ? 2.0 : 1.0, sl = min(floor(qo.x / op.x * two), two - 1.0), kind = floor(fract(h.z * 17.7 + sl * 0.37) * 35.99), hang = kind >= 33.0 ? 1.0 : 0.0;
        float room_ = max(op.x / two - 0.36, 0.0), xc = (sl + 0.5) * op.x / two + (fract(h.w * 9.1 + sl * 0.61) - 0.5) * room_, y0 = hang > 0.5 ? op.y - 0.5 : (bare ? 0.07 : Bk.y) - 0.02;
        // the board they stand on, seen from above, and the shadow at their foot
        float ys = y0 + 0.02, dh = (q3.y - ys) / max(-s.y, 1e-3);
        if (hang < 0.5 && s.y < 0.0 && dh > 0.0 && dh < 0.13) {
          vec2 e5 = vec2(q3.x + s.x * dh - xc, dh - 0.05) / vec2(0.085, 0.055); float sh = 1.0 - 0.62 * exp(-dot(e5, e5)), k5 = 1.0 - smoothstep(0.115, 0.13, dh);
          ga = mix(ga, vec3(0.42, 0.41, 0.38) * sh, k5); in_ = mix(in_, vec3(0.42, 0.41, 0.38) * sh * (blur * 0.35 + out_ * 0.10), k5); ca = max(ca, k5);
        }
        vec2 u = vec2((qo.x - xc) * (fract(h.w * 23.0) < 0.5 ? 2.0 : -2.0) + 0.5, (qo.y - y0) * 2.0);
        if (u.x > 0.01 && u.x < 0.99 && u.y > 0.01 && u.y < 0.99) {
          float ci = mod(kind, 9.0); vec2 at = (vec2(mod(ci, 3.0), floor(ci / 3.0)) + u) / 3.0;
          vec4 t4 = textureLod(fRooms, vec3(at, ${f(SILL_LAYER)} + floor(kind / 9.0)), clamp(log2(max(px * 341.0, 1.0)), 0.0, 4.0));
          ga = mix(ga, flin(t4.rgb) * 0.85, t4.a); in_ = mix(in_, flin(t4.rgb) * blur * 0.25, t4.a); sunIn *= 1.0 - t4.a; ws = mix(ws, 0.9, t4.a); ca = max(ca, t4.a);
        }
      }
      if (shop && room == 10.0 && q3.y < 2.4) {
        // the letting sign: a printed board that leans in the window or is taped to it
        float bw = 0.62 + 0.3 * hf.y, bx = min(op.x * 0.5, 0.35 + bw * 0.5) + max(op.x - 0.7 - bw, 0.0) * (0.15 + 0.5 * fh3(vec3(id, sd + 2.0))), by = 0.75 + 0.35 * hf.z, tilt = 0.05 * (hf.w - 0.5);
        vec2 b2 = vec2((q3.x - bx) + tilt * (q3.y - by), (q3.y - by) - tilt * (q3.x - bx)) / vec2(bw, bw * 0.62) + 0.5;
        float on = bcov(b2.x, 0.0, 1.0, px / bw) * bcov(b2.y, 0.0, 1.0, px / (bw * 0.62)) * step(0.8, op.x);
        if (on > 0.0) {
          vec2 lt = (clamp(vec2(0.5 + (b2.x - 0.5) * 0.76, (b2.y - 0.45) / 0.42), 0.004, 0.996) + vec2(1.0, 0.0)) / vec2(2.0, 16.0); // the 96th name of the sheet: for lease
          float ink = smoothstep(0.15, 0.55, textureLod(fAlb, vec3(lt, ${f(L.names2)}), clamp(log2(px / bw * 380.0), 0.0, 5.0)).g) * step(0.45, b2.y) * step(b2.y, 0.87), rows = step(0.10, b2.y) * step(b2.y, 0.34) * step(0.16, b2.x) * step(b2.x, 0.84) * step(0.45, fract(b2.y * 12.5)) * step(0.25, fnoise(vec2(b2.x * 1.7, floor(b2.y * 12.5)) + sd));
          vec3 pb = hf.x < 0.5 ? vec3(0.42, 0.035, 0.03) : vec3(0.66, 0.65, 0.62), pi = hf.x < 0.5 ? vec3(0.72, 0.71, 0.68) : vec3(0.36, 0.03, 0.03); pb = mix(pb, pi, max(ink, rows * 0.8));
          ga = mix(ga, pb, on); in_ = mix(in_, pb * blur * 0.2, on); sunIn *= 1.0 - on; ca = max(ca, on); ws = mix(ws, 1.0, on);
        }
      }
      // the opening shades what hangs in it: from the head down, and a little from the jambs
      shy = 0.42 + 0.58 * smoothstep(-0.02, 0.36, op.y - qc.y); shx = 0.72 + 0.28 * smoothstep(0.0, 0.16, min(qc.x, op.x - qc.x));
      #ifdef FAC_ROOM
      // not deeper than the last things that stand in a shop: walls of the house that are nearer than the back of the room would show black
      f_hit = P - V * (ca > 0.5 ? 0.01 : ((kb & ${FURNISHED}) != 0 ? z : min(z, 3.05)) / dz0);
      #endif
      #endif
      // ---- dust on the glass, washed down by rain, thicker towards the corners
      float dirt = fnoise(q3 * vec2(1.3, 0.35) + h.zw * 3.0), corner = exp(-min(e2.x, e2.y) * 26.0) * step(0.0, min(e2.x, e2.y)); if (bare) corner = exp(-min(min(q3.x, op.x - q3.x) - 0.05, q3.y - 0.07) * 24.0);
      vec3 film = vec3(0.012, 0.0115, 0.010) * (0.35 + 1.4 * dirt * dirt + 1.6 * clamp(corner, 0.0, 1.0)); 
      wc = ga * shy * shx + film; wr = 0.03 + 0.03 * dirt; wg = 1.0; wn = gn; we = in_ * 0.84; wao = 1.0;
      #ifdef FAC_ROOM
      wc = ga * shy * shx; wr = 1.0; wg = 0.0;
      #endif
      wf = off || curtain ? 2.0 + 4.5 * step(0.45, fh1(sd * 0.71)) * fh1(sd * 1.37) : shop ? 2.0 : old > 0.5 ? 2.6 : 3.6;   // one pane, or two
      wc = mix(wc, vec3(0.05, 0.052, 0.055), 0.4 * screen); we *= 1.0 - 0.45 * screen; sunIn *= 1.0 - 0.45 * screen; wg *= 1.0 - 0.6 * screen;
      if (curtain) { vec3 gt = mix(vec3(0.62, 0.8, 0.86), vec3(0.8, 0.84, 0.8), fh1(sd * 2.17)); we *= gt * 0.8; wc *= gt; sunIn *= gt * 0.7; }
      // direct sun on what hangs there: past the reveal and between the bars
      if (L.z > 0.02 && ca > 0.02) { vec2 a = qc + ls * (rev + 0.085), e4, i4; ws *= bcov(a.x, 0.0, op.x, 0.012) * bcov(a.y, 0.0, op.y, 0.012) * (0.12 + 0.88 * panes(a, op, A, Bk, a.y > Bk.x * op.y, vec2(0.012), e4, i4)); }
      // ---- frame
      float inner = g * (1.0 - g2), fr = 1.0 - g;
      if (fr + inner > 0.001) {
        float fb = 1.0 - (1.0 - fr) * (1.0 - inner);
        vec3 fc = sash * mix(1.0, 0.45, inner / max(fb, 1e-3));
        float a1 = 1.0; if (rev > 0.0 && L.z > 0.02) { vec2 a = q1 + ls * rev; a1 = bcov(a.x, 0.0, op.x, 0.03) * bcov(a.y, 0.0, op.y, 0.03); }
        wc = mix(wc, fc, fb); wr = mix(wr, 0.42, fb); wg *= 1.0 - fb; we *= 1.0 - fb; sunIn *= 1.0 - fb; wf = mix(wf, 1.0, fb); wn = normalize(mix(wn, N, fb)); wao = mix(wao, 0.92 * (0.55 + 0.45 * smoothstep(0.0, 0.22, op.y - q1.y)), fb); ws = mix(ws, a1, fb);
      }
      f_sunIn = sunIn * open * 0.84;
    }
    c = mix(c, wc, open); r = mix(r, wr, open); ao = mix(ao, wao * vFtint.a, open); glass = mix(glass, wg, open); emit = we * open; f0 = mix(f0, wf, open);
    nw = normalize(mix(nw, wn, open)); f_sun = mix(1.0, ws, open);
  }
  if (curtain) {
    // mullions on the cell borders
    float m = max(1.0 - bcov(p.x, 0.035, cell.x - 0.035, fw.x), 0.6 * (1.0 - bcov(p.y, 0.03, cell.y - 0.03, fw.y)));
    c = mix(c, trimC, m); r = mix(r, 0.38, m); glass *= 1.0 - m; emit *= 1.0 - m; f_sunIn *= 1.0 - m; f0 = mix(f0, 1.5, m); nw = normalize(mix(nw, N, m));
  }
  #ifdef FAC_ROOM
  f0 = 0.0;
  #endif
  f_alb = c; f_nrm = nw; f_rough = max(r, 0.03 + smoothstep(100.0, 900.0, dist) * 0.12); f_ao = ao; f_glass = glass; f_emit = emit; f_f0 = f0;
}
`;
