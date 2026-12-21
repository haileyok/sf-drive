import { BOARD, FURNITURE, LAYERS, L, METAL, USE } from "./layers";
import { LAMPS_GLSL, WINDOW_GLSL } from "./window";
import { NIGHT } from "../core/accents";

const f = (v: number) => (Number.isInteger(v) ? `${v}.0` : String(+v.toFixed(5)));
const farr = (a: readonly number[]) => `float[${a.length}](${a.map(f).join(",")})`;

/** Surface of walls, roofs and trim; the window shader comes from window.ts. */
export const FACADE_GLSL = /* glsl */ `
/**
 * What the sides and undersides of trim get of the street lamps. cityAround asks the map of their light 2.5 m from the wall in the direction in which a face looks: for a front that is the pavement, but beside a casing
 * or below a cornice it is still the wall, where the map is dark, and every frame had a black edge at night. So the pavement is looked for on both sides, and about half of what is there comes round the corner.
 */
vec3 lampBeside(vec3 P, vec3 N) {
  if (cityLamp.x < 0.001 || cityLamp.w < 0.5) return vec3(0.0);
  float l = length(N.xz); vec2 n = l > 0.3 ? N.xz / l : vec2(0.0), t = l > 0.3 ? vec2(-n.y, n.x) * 2.3 : vec2(2.3, 0.0), at = P.xz + n * 0.8; float h = P.y - texture2D(citySkyMap, cityUv(P.xz)).b;
  vec3 e = max(lampFall(texture2D(cityLampMap, cityUv(at + t)), h, N), lampFall(texture2D(cityLampMap, cityUv(at - t)), h, N));
  if (l <= 0.3) e = max(e, max(lampFall(texture2D(cityLampMap, cityUv(at + t.yx)), h, N), lampFall(texture2D(cityLampMap, cityUv(at - t.yx)), h, N)));
  return e * (0.5 * cityLamp.x);
}
precision highp sampler2DArray;
uniform sampler2DArray fAlb; uniform sampler2DArray fNrm; uniform sampler2DArray fRooms; uniform sampler2D fNoise;
varying vec2 vFuv; varying vec4 vFtint; varying vec2 vFdat; flat varying vec3 vFid;
#ifdef FAC_GLASS
flat varying vec4 vFtrim; flat varying vec4 vFwin; flat varying vec4 vFwin2; flat varying vec2 vFhome;
uniform highp sampler2D fSky; vec3 f_sunIn;
#ifdef FAC_ROOM
vec3 f_hit;
#endif
#endif
vec3 f_alb, f_nrm, f_emit, f_wallN; float f_rough, f_ao, f_sun, f_f0, f_glass, f_metal;
#ifdef FAC_GLASS
#define F_WEAR 0.3
#else
#define F_WEAR vFdat.y
#endif
const float F_SCALE[${LAYERS.length}] = ${farr(LAYERS.map((l) => (l.size ? 1 / l.size : 1)))};
const float F_GAIN[${LAYERS.length}] = ${farr(LAYERS.map((l) => (l.gain === 2 ? 1.5 : l.gain)))};

float fh1(float n) { return fract(sin(n * 91.3458) * 47453.5453); }
float fh2(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float fh3(vec3 p) { p = fract(p * 0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
/** Noise needs no reading along the slant of a wall: one level, from the shorter side of the pixel. */
vec4 fnoise4(vec2 p) { vec2 a = dFdx(p), b = dFdy(p); float u = dot(a, a), v = dot(b, b); return textureLod(fNoise, p, 0.5 * log2(max(min(u, v), 0.09 * max(u, v)) * 1048576.0 + 1e-12)); }
float fnoise(vec2 p) { return fnoise4(p).r; }
vec3 flin(vec3 c) { return pow(c, vec3(2.2)); }

/**
 * What a board (BOARD, parts.ts) shines with at this hour: its colour times its strength, nothing when it is out. mark: kind, colour, hour; seed: of the house.
 * By day the tubes of neon signs burn all the same.
 */
const vec3 F_TONES[8] = vec3[8](vec3(1.0, 0.07, 0.035), vec3(1.0, 0.27, 0.04), vec3(1.0, 0.72, 0.43), vec3(1.0, 0.13, 0.36), vec3(0.10, 0.72, 1.0), vec3(0.10, 0.22, 1.0), vec3(0.08, 1.0, 0.30), vec3(0.92, 0.97, 1.0));
vec3 boardLight(int mark, float seed) {
  int kind = mark >> 5; float h = seed * 0.173 + float(mark & 31) * 0.37, t = fClock.x < 12.0 ? fClock.x + 24.0 : fClock.x;
  if (kind == ${BOARD.plain} || t > (kind == ${BOARD.neon} || kind == ${BOARD.box} ? 22.2 : 20.9) + 4.5 * fh1(h + 0.31) * fh1(h + 0.77)) return vec3(0.0);
  float e = kind == ${BOARD.lamps} || kind == ${BOARD.lens} ? 0.05 + 0.13 * fh1(h + 0.13) : kind == ${BOARD.box} ? 0.07 + 0.06 * fh1(h + 0.13) : 0.13 + 0.10 * fh1(h + 0.13);
  // one tube in fifteen is about to go
  if (kind == ${BOARD.neon} && fh1(h + 0.5) > 0.93) e *= 0.55 + 0.45 * step(0.12, fh1(floor(fClock.w * 11.0) * 0.17 + h));
  return F_TONES[(mark >> 2) & 7] * e * ${f(NIGHT.sign)} * fClock.z * max(fClock.y, kind == ${BOARD.neon} ? 0.10 : 0.0);
}
/** How much ink there is at a place on a sheet of names. */
float inked(vec3 c) { return pow(c.g, 2.2); }
/** A board with a name on it: painted, or letters that shine; or the lens of a lamp above it. */
void boardSurf(vec2 uvm, vec3 N, vec3 T, vec3 B) {
  float name = floor(vFdat.y * 255.0 + 0.5), i = mod(name, 32.0); int mark = int(vFdat.x * 255.0 + 0.5), kind = mark >> 5;
  vec3 tint = flin(vFtint.rgb) * 0.8, on = boardLight(mark, vFid.y);
  f_nrm = N; f_rough = 0.42; f_ao = vFtint.a; f_sun = mix(1.0, f_ao, 0.4); f_alb = tint;
  if (kind == ${BOARD.lens}) { f_emit = on * 16.0; return; }
  vec2 cell = vec2(mod(i, 2.0), 15.0 - floor(i * 0.5)), e = abs(uvm - 0.5), fw = fwidth(uvm) * vec2(512.0, 64.0); float in_ = step(max(e.x, e.y), 0.5), lod = log2(max(max(fw.x, fw.y) * 0.8, 1.0));
  vec3 at = vec3((clamp(uvm, 0.004, 0.996) + cell) / vec2(2.0, 16.0), ${f(L.names0)} + floor(name / 32.0));
  float raw = inked(texture(fAlb, at).rgb) * in_, m = smoothstep(0.08, 0.55, raw * (1.0 + 0.4 * min(lod, 3.0))), lum = dot(tint, vec3(0.2126, 0.7152, 0.0722)), k5 = float(mark & 31) * 0.31 + vFid.y;
  vec3 tone = F_TONES[(mark >> 2) & 7];
  if (kind <= ${BOARD.box}) {
    // letters on a painted board or on a glowing one
    int hue = int(fh1(k5) * 4.99); hue += hue > 2 ? 2 : hue > 1 ? 1 : 0;   // no white and nothing pale
    vec3 ink = lum > 0.22 ? mix(vec3(0.03, 0.035, 0.04), F_TONES[hue] * vec3(0.42, 0.18, 0.34), step(0.55, fh1(k5 + 0.7)) * step(1.5, float(kind)) * step(0.55, lum)) : vec3(0.86, 0.82, 0.72);
    f_alb = mix(tint, ink, m);
    vec3 d = texture(fNrm, at).xyz; vec2 n = (d.xy * 2.0 - 1.0) * (kind == ${BOARD.box} ? 0.2 : 1.0); f_nrm = normalize(N + T * n.x + B * n.y); if (kind == ${BOARD.box}) f_rough = 0.22;
    // the lamps stand above it; or tubes lie behind the face, one over the other
    f_emit = f_alb * on * (kind == ${BOARD.box} ? 1.0 + 0.10 * sin(uvm.y * 9.0) : 0.35 + 1.3 * smoothstep(-0.4, 1.3, uvm.y));
    return;
  }
  // what the letters throw on the board: the same picture, blurred; the next names begin right beside it, half a texel away from the rim they are not in it yet
  float l1 = min(max(lod, 2.4), 5.0), l2 = min(max(lod, 4.0), 5.0), away = smoothstep(0.50, 0.45, e.x) * exp(-max(e.y - 0.43, 0.0) * 8.0);
  vec2 r1 = exp2(ceil(l1) - 1.0) / vec2(512.0, 64.0), r2 = exp2(ceil(l2) - 1.0) / vec2(512.0, 64.0);
  float near = inked(textureLod(fAlb, vec3((clamp(uvm, r1, 1.0 - r1) + cell) / vec2(2.0, 16.0), at.z), l1).rgb) * away, wide = inked(textureLod(fAlb, vec3((clamp(uvm, r2, 1.0 - r2) + cell) / vec2(2.0, 16.0), at.z), l2).rgb) * away;
  if (kind == ${BOARD.letters}) { f_alb = mix(tint, mix(vec3(0.7), tone, 0.6), m); f_emit = on * (m * 2.6 + (near * 0.5 + wide * 0.6) * (0.05 + tint)); }
  else if (kind == ${BOARD.halo}) { f_alb = mix(tint, vec3(0.30, 0.29, 0.27), m); f_rough = mix(0.5, 0.3, m); f_emit = on * (1.0 - m) * (near * 1.6 + wide * 1.2) * (0.08 + tint) * 2.0; }
  else {
    // tubes along the edges of the letters; from where those are too fine for the screen, one as wide as the letter
    float soft = inked(textureLod(fAlb, at, max(lod, 0.7)).rgb) * in_, hollow = 1.0 - smoothstep(-1.3, -0.5, log2(max(fw.x, fw.y))), tube = smoothstep(mix(0.22, 0.10, hollow), mix(0.62, 0.32, hollow), soft) * (1.0 - smoothstep(0.50, 0.86, soft) * hollow);
    f_alb = mix(tint, mix(vec3(0.62), tone, 0.45), tube * 0.8);
    f_emit = mix(on, vec3(dot(on, vec3(0.5))), 0.30) * tube * mix(4.2, 7.0, hollow) + on * (near * 0.9 + wide * 0.9) * (0.06 + tint);
  }
}

/** Wall layer with tint and weathering. n: tangent-space normal xy. */
void wallSurf(int l, vec2 uvm, vec3 tint, vec3 P, float dist, out vec3 c, out vec2 n, out float r) {
  vec2 uv = uvm * F_SCALE[l];
  c = texture(fAlb, vec3(uv, float(l))).rgb;
  vec3 d = texture(fNrm, vec3(uv, float(l))).xyz;
  if ((l == ${L.stucco} || l == ${L.concrete}) && dist < 90.0) {
    // no joints that have to meet: the same picture once more, elsewhere and a little larger, in spots, so that nothing comes back every two metres
    float m = smoothstep(0.40, 0.60, fnoise(uvm * 0.137 + vFid.y * 0.31) + 0.35 * (c.g - 0.5)); vec3 q = vec3(uv * 0.83 + vec2(0.37, 0.61) + vFid.y * 0.17, float(l));
    c = mix(c, texture(fAlb, q).rgb, m); d = mix(d, texture(fNrm, q).xyz, m);
  }
  c = flin(c) * F_GAIN[l];
  n = (d.xy * 2.0 - 1.0) * (1.0 - 0.55 * smoothstep(50.0, 220.0, dist)) * (l == ${L.stucco} ? 0.55 : 1.0); r = d.z;
  c *= tint;
  float hag = vFdat.x * 25.5, wear = l < 100 ? F_WEAR : 0.2, sd = vFid.y, close = 1.0 - smoothstep(30.0, 90.0, dist);
  bool boards = l == ${L.lap} || l == ${L.drop}, wood = boards || l == ${L.fish} || l == ${L.shake} || l == ${L.trim}, plaster = l == ${L.stucco} || l == ${L.brickpaint} || l == ${L.concrete};
  float blotch = fnoise(P.xz * 0.021 + P.y * 0.017 + sd * 0.37), fine = fnoise(vec2(uvm.x * 0.23 + sd * 0.13, uvm.y * 0.021)), fine2 = fnoise(vec2(uvm.x * 0.71 + sd * 0.29, uvm.y * 0.034 + 0.4));
  if (boards) {
    // every board took the paint a little differently
    float bh = l == ${L.lap} ? ${f(1.6 / 14)} : ${f(1.6 / 9)}, row = floor(uvm.y / bh), len = 2.4 + 2.4 * fh1(row * 0.37 + sd);
    c *= 0.945 + 0.11 * fh2(vec2(row + sd, floor(uvm.x / len + fh1(row * 1.7 + sd) * 7.0)));
  }
  // paint fades where the sun stands in the afternoon
  float bake = max(dot(f_wallN, vec3(-0.48, 0.24, -0.84)), 0.0) * (0.4 + wear) * (wood || plaster ? 1.0 : 0.2);
  c = mix(c, (c * 0.45 + dot(c, vec3(0.25, 0.6, 0.15)) * 0.62) * vec3(1.03, 1.01, 0.96), 0.30 * bake * (0.6 + 0.8 * blotch));
  if (plaster && dist < 120.0) {
    // painted-out scrawls near the ground, mended spots higher up, stretches that were painted anew: rectangles with ragged edges in nearly the same colour
    float rag = (fnoise(uvm * 0.9) - 0.5) * 0.10, e = 0.012 + dist * 0.0006;
    for (int i = 0; i < 3; i++) {
      vec2 cs = i == 0 ? vec2(3.1, 400.0) : i == 1 ? vec2(4.3, 5.1) : vec2(10.7, 7.3), q = vec2(uvm.x + (i == 2 ? sd * 1.7 : 0.0), i == 0 ? hag : uvm.y) / cs, id = floor(q); q = (q - id) * cs;
      vec4 h = vec4(fh2(id + sd), fh2(id.yx + sd * 1.3 + 5.0), fh2(id + sd * 0.7 + 11.0), fh2(id.yx + sd * 0.3 + 17.0));
      if (h.x > (i == 0 ? 0.62 : i == 1 ? 0.86 : 0.74) - 0.2 * wear) {
        vec2 lo = i == 0 ? vec2(0.2 + 0.7 * h.y, 0.4 + 0.7 * h.z) : i == 1 ? vec2(0.4, 0.5) + h.yz * 1.6 : vec2(0.3, 0.3) + h.yz * vec2(4.0, 2.6), hi = lo + (i == 0 ? vec2(0.7 + 1.3 * h.w, 0.35 + 0.9 * h.y) : i == 1 ? vec2(0.35 + 1.4 * h.w, 0.3 + 1.0 * h.z) : vec2(1.6 + 4.4 * h.w, 1.1 + 3.0 * h.y));
        vec2 m = smoothstep(lo - e, lo + e, q + rag) * (1.0 - smoothstep(hi - e, hi + e, q - rag));
        c *= mix(vec3(1.0), i == 0 ? mix(vec3(0.84, 0.85, 0.87), vec3(1.12, 1.10, 1.06), h.w) : i == 1 ? vec3(1.05, 1.05, 1.04) : mix(vec3(0.90, 0.895, 0.88), vec3(1.07, 1.07, 1.08), step(0.45, h.z)), m.x * m.y * (0.75 + 0.4 * fine2));
      }
    }
    if (l != ${L.concrete} && dist < 35.0) {
      // hair cracks, in some spots only
      vec2 cp = uvm * vec2(0.034, 0.021) + (fnoise4(uvm * 0.17).rg - 0.5) * 0.012 + sd * 0.17; float cr = abs(textureLod(fNoise, cp, 4.5).r - 0.5), w = fwidth(cr) + 1e-5;
      float some = smoothstep(0.52, 0.62, fnoise(uvm * 0.043 + sd * 0.53)) * (0.3 + wear) * (1.0 - smoothstep(10.0, 35.0, dist));
      c *= 1.0 - 0.45 * (1.0 - smoothstep(w * 0.3, w * 1.2, cr)) * some;
    }
  }
  float streak = (smoothstep(0.44, 0.74, fine) + 0.5 * smoothstep(0.5, 0.75, fine2)) * wear;
  float splash = smoothstep(1.6, 0.0, hag) * (0.3 + 0.7 * fnoise(uvm * 0.19 + 0.3)) * 0.42;
  float shade = clamp((1.0 - vFtint.a) * 1.15, 0.0, 1.0) * (0.25 + 1.5 * smoothstep(0.30, 0.72, fine * 0.6 + fine2 * 0.4));
  float grime = clamp(streak * 0.42 + splash + shade * (0.42 + wear), 0.0, 0.85);
  c *= 0.86 + 0.28 * blotch;
  float need = clamp(wear * 0.9 + splash * 0.5 + min(shade, 0.5) * 0.3 + bake * 0.35 - 0.30, 0.0, 0.8);
  if (wood && close > 0.0 && need > 0.0) {
    // paint lifts where water stands and where the sun bakes, in a few spots and mostly along the lower edges of boards: grey wood and old primer under it. About one per cent of a neglected wall, nothing on a kept one
    vec2 g = vec2(fnoise4(uvm * vec2(0.071, 0.093) + sd * 0.23).r, fnoise4(uvm * vec2(0.23, 0.19) + sd * vec2(0.7, 0.2)).r) - 0.5;
    float spot = smoothstep(0.44, 0.70, fnoise4(uvm * vec2(0.13, 0.21) + sd * 0.41 + g * vec2(0.8, 0.4)).r), at = uvm.y / (l == ${L.lap} ? ${f(1.6 / 14)} : ${f(1.6 / 9)}), edge = boards ? exp(-5.0 * fract(at)) : 0.3;
    // each board peels for itself
    float v = fnoise4(uvm * vec2(0.37, 1.07) + sd * vec2(0.3, 0.7) + g.yx * vec2(1.1, 1.6) + (boards ? fh1(floor(at) * 0.73 + sd) : 0.0)).r * 0.78 + fnoise4(uvm * vec2(0.71, 1.3) + g.yx * vec2(1.3, 1.7)).b * 0.22;
    float th = 0.80 - need * (0.04 + 0.25 * spot) - 0.24 * edge * need * (0.1 + 0.9 * spot), fl = smoothstep(th, th + 0.02, v) * close, rim = smoothstep(th - 0.03, th, v) * close - fl;
    c = mix(c, mix(vec3(0.30, 0.255, 0.20), vec3(0.42, 0.40, 0.36), smoothstep(0.4, 0.6, fine2)) * (0.7 + 0.6 * fnoise4(uvm * vec2(0.7, 9.0)).r), fl * 0.9); c *= 1.0 - 0.22 * max(rim, 0.0); r = mix(r, 0.85, fl);
  }
  c = mix(c, c * vec3(0.42, 0.38, 0.33) + vec3(0.004, 0.0035, 0.003), grime);
  r = clamp(r + grime * 0.2, 0.0, 1.0);
}

${LAMPS_GLSL}
#ifdef FAC_GLASS
${WINDOW_GLSL}
#endif

void facadeSurface(vec3 P, vec3 N, vec3 V, float dist) {
  vec3 T = abs(N.y) > 0.9995 ? vec3(1.0, 0.0, 0.0) : normalize(vec3(-N.z, 0.0, N.x)), B = cross(T, N);
  f_wallN = N; f_emit = vec3(0.0); f_glass = 0.0; f_f0 = 1.0; f_sun = 1.0; f_metal = 0.0;
  #ifdef FAC_GLASS
  f_sunIn = vec3(0.0);
  #ifdef FAC_ROOM
  f_hit = P;
  #endif
  windowSurface(P, N, V, T, B, dist);
  #else
  vec2 n; int l = int(vFid.x);
  if (l == ${L.names0}) { boardSurf(vFuv, N, T, B); return; }
  if (l == ${FURNITURE}) {
    // it has its light with it, that of the sky and that of the lamps; only the sun comes in as it does everywhere. Behind glass
    vec4 hf = fract(vFid.y * vec4(0.618034, 0.754878, 0.569840, 0.819173)); int g1, g2; vec3 c1, c2;
    roomLamps(${USE.shop}, hf.wxyz, hf, shopKind(vFid.y), g1, c1, g2, c2);
    // where it stands in the room is in its texture coordinates (furnitureAt)
    vec2 at = vFuv - vec2(floor(vFuv.x / 128.0) * 128.0 + 16.0, floor(vFuv.y / 16.0) * 16.0); float w = floor(vFuv.x / 128.0) * 0.1; c1 += leftOn(shopKind(vFid.y), hf, vec2(at.x - w * 0.5, at.y), w);
    f_alb = flin(vFtint.rgb); f_nrm = N; f_rough = 0.6; f_ao = 0.0; f_sun = 0.8;
    f_emit = f_alb * mix(vec3(1.0), vec3(0.78 + 0.34 * hf.w, 0.96, 1.16 - 0.34 * hf.w), 0.6) * (vFdat.x * vFdat.x * vec3(0.95, 1.0, 1.05) * fSunDir.w * 0.8 + vFdat.y * vFdat.y * 4.0 * c1) * 0.84;
    return;
  }
  if (l >= ${METAL}) {
    // handles, hinges, tubes: bare metal, a little dull where hands don't reach
    float s = fnoise(vFuv * 3.0);
    f_alb = flin(vFtint.rgb) * (0.82 + 0.3 * s); f_metal = 1.0; f_rough = clamp(vFdat.y + 0.25 * (s - 0.4), 0.08, 1.0); f_nrm = N; f_ao = vFtint.a; f_sun = 1.0; return;
  }
  wallSurf(l, vFuv, flin(vFtint.rgb), P, dist, f_alb, n, f_rough);
  f_nrm = normalize(N * sqrt(max(0.05, 1.0 - dot(n, n))) + T * n.x + B * n.y);
  f_ao = vFtint.a; f_sun = mix(1.0, f_ao, 0.4);
  #endif
  f_alb = clamp(f_alb, 0.0, 0.92);
}
`;
