import { LAYERS, L, SASH, SASH_COLORS, SASH_TABLE, USE } from "./layers";

const f = (v: number) => (Number.isInteger(v) ? `${v}.0` : String(+v.toFixed(5)));
const farr = (a: readonly number[]) => `float[${a.length}](${a.map(f).join(",")})`;
const v3arr = (a: readonly (readonly number[])[]) => `vec3[${a.length}](${a.map((c) => `vec3(${c.map((v) => f((v / 255) ** 2.2)).join(",")})`).join(",")})`;

/** Surface of walls, roofs and trim, and the window shader: frames with depth, glass, rooms behind it, light by the clock. */
export const FACADE_GLSL = /* glsl */ `
precision highp sampler2DArray;
uniform sampler2DArray fAlb; uniform sampler2DArray fNrm; uniform sampler2DArray fRooms; uniform sampler2D fNoise;
varying vec2 vFuv; varying vec4 vFtint; varying vec2 vFdat; flat varying vec3 vFid;
#ifdef FAC_GLASS
flat varying vec4 vFtrim; flat varying vec4 vFwin; flat varying vec4 vFwin2;
#endif
vec3 f_alb, f_nrm, f_emit; float f_rough, f_ao, f_sun, f_f0, f_glass, f_metal;
const float F_SCALE[${LAYERS.length}] = ${farr(LAYERS.map((l) => (l.size ? 1 / l.size : 1)))};
const float F_GAIN[${LAYERS.length}] = ${farr(LAYERS.map((l) => (l.gain === 2 ? 1.5 : l.gain)))};

float fh1(float n) { return fract(sin(n * 91.3458) * 47453.5453); }
float fh2(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float fh3(vec3 p) { p = fract(p * 0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
float fnoise(vec2 p) { return texture(fNoise, p).r; }
vec3 flin(vec3 c) { return pow(c, vec3(2.2)); }

/** Wall layer with tint and weathering. n: tangent-space normal xy. */
void wallSurf(int l, vec2 uvm, vec3 tint, vec3 P, float dist, out vec3 c, out vec2 n, out float r) {
  vec2 uv = uvm * F_SCALE[l];
  c = flin(texture(fAlb, vec3(uv, float(l))).rgb) * F_GAIN[l];
  vec3 d = texture(fNrm, vec3(uv, float(l))).xyz;
  n = (d.xy * 2.0 - 1.0) * (1.0 - 0.55 * smoothstep(50.0, 220.0, dist)) * (l == ${L.stucco} ? 0.55 : 1.0); r = d.z;
  if (l == ${L.signs}) {
    // letters on a painted board
    float m = smoothstep(0.08, 0.55, c.r); tint *= 0.8; vec3 ink = dot(tint, vec3(0.33)) > 0.22 ? vec3(0.03, 0.035, 0.04) : vec3(0.86, 0.82, 0.72);
    c = mix(tint, ink, m); r = 0.42;
    return;
  }
  c *= tint;
  float hag = vFdat.x * 25.5, wear = vFdat.y, sd = vFid.y;
  float blotch = fnoise(P.xz * 0.021 + P.y * 0.017 + sd * 0.37), fine = fnoise(vec2(uvm.x * 0.23 + sd * 0.13, uvm.y * 0.021));
  float streak = smoothstep(0.42, 0.72, fine) * wear;
  float splash = smoothstep(1.6, 0.0, hag) * (0.3 + 0.7 * fnoise(uvm * 0.19 + 0.3)) * 0.42;
  float shade = clamp((1.0 - vFtint.a) * 0.75, 0.0, 1.0) * (0.55 + 0.9 * fine);
  float grime = clamp(streak * 0.42 + splash + shade * (0.35 + wear), 0.0, 0.85);
  c *= 0.86 + 0.28 * blotch;
  c = mix(c, c * vec3(0.42, 0.38, 0.33) + vec3(0.004, 0.0035, 0.003), grime);
  r = clamp(r + grime * 0.2, 0.0, 1.0);
}

#ifdef FAC_GLASS
const vec4 F_SA[${SASH_TABLE.length}] = vec4[${SASH_TABLE.length}](${SASH_TABLE.map((s) => `vec4(${s.slice(0, 4).map(f).join(",")})`).join(",")});
const vec4 F_SB[${SASH_TABLE.length}] = vec4[${SASH_TABLE.length}](${SASH_TABLE.map((s) => `vec4(${s.slice(4, 8).map(f).join(",")})`).join(",")});
const vec3 F_SASH[${SASH_COLORS.length}] = ${v3arr(SASH_COLORS)};

float bcov(float x, float lo, float hi, float w) { return clamp((x - lo) / w + 0.5, 0.0, 1.0) - clamp((x - hi) / w + 0.5, 0.0, 1.0); }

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

/** Lamp colour times brightness of a room, following the clock. h: four random numbers of the room. */
vec3 roomLight(int use, vec4 h, float floorR) {
  float t = fClock.x < 12.0 ? fClock.x + 24.0 : fClock.x, on = 0.0;
  vec3 warm = mix(vec3(1.0, 0.56, 0.24), vec3(1.0, 0.74, 0.46), h.w);
  if (use == ${USE.home}) {
    on = step(17.2 + 2.8 * h.x, t) * step(t, 21.4 + 3.4 * h.y * h.y + 0.6 * h.x) * step(h.z, 0.62);
    on = max(on, step(29.6 + 2.0 * h.x, t) * step(t, 31.3 + 1.4 * h.y) * step(0.66, h.z) * step(h.z, 0.88));
    on = max(on, step(0.965, h.z) * step(18.0, t) * step(t, 31.0));
    if (h.w > 0.86) warm = vec3(1.0, 0.86, 0.68);
    return warm * on * (0.28 + 0.5 * h.y);
  }
  if (use == ${USE.office}) {
    // whole floors stay lit for the cleaners; single rooms for whoever works late
    float busy = t < 18.0 ? 0.92 : t < 23.0 ? mix(0.80, 0.16, (t - 18.0) / 5.0) : t < 30.0 ? 0.09 : t < 32.5 ? mix(0.1, 0.85, (t - 30.0) / 2.5) : 0.92;
    on = step(mix(floorR, h.x, 0.55), busy);
    return mix(vec3(1.0, 0.84, 0.63), vec3(0.93, 0.97, 1.0), h.w * h.w) * on * (0.34 + 0.22 * h.y);
  }
  if (use == ${USE.shop}) {
    float close = 19.5 + 3.5 * h.x;
    on = (t < close || t > 32.0 + h.y) ? 1.0 : 0.16 * step(0.4, h.z);
    return mix(vec3(1.0, 0.72, 0.44), vec3(1.0, 0.92, 0.8), h.w) * on * 0.75;
  }
  if (use == ${USE.church}) return vec3(1.0, 0.68, 0.36) * step(17.5, t) * step(t, 21.5) * 0.25 * step(h.z, 0.7);
  return vec3(1.0, 0.76, 0.5) * mix(0.5, 1.0, step(17.0, t)) * step(t, 31.0 + h.x) * 0.42 * step(h.z, 0.9);
}

float faa(float x, float lo, float hi, float w) { return smoothstep(lo - w, lo + w, x) - smoothstep(hi - w, hi + w, x); }
/** The other side of the street in a window: rgb radiance, a = how much of the sky it hides. */
vec4 canyon(vec3 P, vec3 N, vec3 R, vec3 amb) {
  float o = max(dot(R, N), 0.02);
  vec3 S = vec3(N.x, 0.0, N.z);
  float hag = vFdat.x * 25.5, tall = 13.0;
  if (cityLamp.w > 0.5) { vec4 s = texture(citySkyMap, cityUv(P.xz + N.xz * 14.0)); hag = max(P.y - s.b, 0.0); tall = s.g; }
  // no houses opposite: trees and hedges at the end of the lawn
  float park = 1.0 - smoothstep(2.5, 5.5, tall), D = mix(20.0, 45.0, park), t = D / o;
  tall = mix(tall, 7.5, park);
  vec3 T = vec3(-N.z, 0.0, N.x);
  float x = dot(P, T) + dot(R, T) * t, y = hag + R.y * t;
  float side = floor(dot(P, S) / 60.0), lot = floor(x / 7.6), hl = fh2(vec2(lot, side)), top = tall * (0.78 + 0.44 * hl) + park * 3.0 * (fnoise(vec2(x * 0.011, 0.3)) + 0.7 * fnoise(vec2(x * 0.05, 0.7)) - 0.8);
  float soft = 0.04 + t * 0.006;
  float cover = 1.0 - smoothstep(-soft, soft, y - top);
  float h1 = fh1(hl * 7.3), h2 = fh1(hl * 3.1);
  vec3 base = (h1 < 0.4 ? vec3(0.5, 0.45, 0.36) : h1 < 0.6 ? vec3(0.36, 0.4, 0.42) : h1 < 0.75 ? vec3(0.45, 0.33, 0.27) : h1 < 0.88 ? vec3(0.3, 0.35, 0.3) : vec3(0.55, 0.54, 0.5)) * (0.55 + 0.6 * h2);
  float pw = 7.6 / (2.0 + floor(h2 * 1.99)), gx = fract(x / pw) - 0.5, gy = fract((y - 0.6) / 3.25), sx = soft / pw, sy = soft / 3.25;
  float up = step(3.0, y) * step(y, top - 1.0), win = faa(gx, -0.2, 0.2, sx) * faa(gy, 0.3, 0.82, sy) * up, frame = faa(gx, -0.26, 0.26, sx) * faa(gy, 0.25, 0.88, sy) * up;
  float ground = faa(gx, -0.36, 0.36, sx) * faa(y, 0.2, 2.5, soft) * step(0.4, fh2(vec2(floor(x / pw), 3.0)));
  float cornice = faa(y, top - 0.75, top - 0.1, soft);
  float sun = max(dot(-S, fSunDir.xyz), 0.0) * smoothstep(0.0, 4.0, y - max(0.0, tall - D * max(fSunDir.y, 0.0) / max(length(fSunDir.xz), 0.05)));
  vec3 lit = amb * 0.55 + fSunCol.rgb * sun;
  vec3 paint = mix(base, vec3(0.6, 0.58, 0.53), max(frame, cornice) * 0.75);
  vec3 wall = paint * lit * (1.0 - 0.86 * win) * (1.0 - 0.7 * ground) + win * amb * 0.05;
  vec3 green = vec3(0.045, 0.07, 0.025) * (0.6 + 0.8 * fnoise(vec2(x, y) * 0.02)) * (amb + fSunCol.rgb * (0.25 + sun));
  wall = mix(wall, green, park);
  float on = win * step(0.6, fh2(vec2(floor(x / pw), floor((y - 0.6) / 3.25)))) * fClock.y * step(fClock.x > 12.0 ? fClock.x : 24.0, 23.5) * (1.0 - park);
  wall += vec3(1.0, 0.65, 0.34) * on * 0.1 * fClock.z;
  vec3 street = mix(vec3(0.11), vec3(0.06, 0.09, 0.03), park * step(9.0, t)) * (amb + fSunCol.rgb * max(fSunDir.y, 0.0) * 0.6);
  return vec4(mix(street, wall, smoothstep(-0.1, 0.1, y)), cover);
}

void windowSurface(vec3 P, vec3 N, vec3 V, vec3 T, vec3 B, float dist) {
  int layer = int(vFid.x), kb = int(vFid.z), k = kb & 15, use = int(vFwin2.w);
  bool arch = (kb & 16) != 0, sparse = (kb & 32) != 0;
  vec2 cell = vFwin.xy * vec2(0.05, 0.025), op = vFwin.zw * 0.025;
  float sill = vFwin2.x * 0.025, cas = vFwin2.y * 0.005, rev = vFwin2.z * 0.005, sd = vFid.y;
  vec2 fw = max(fwidth(vFuv), vec2(1e-4)) * 1.1;
  vec2 id = floor(vFuv / cell), p = vFuv - id * cell, o = vec2((cell.x - op.x) * 0.5, sill), q = p - o;
  vec4 h = vec4(fh3(vec3(id, sd)), fh3(vec3(id.yx + 17.0, sd + 3.0)), fh3(vec3(id + 41.0, sd + 9.0)), fh3(vec3(id.yx + 73.0, sd + 21.0)));
  float open = bcov(q.x, 0.0, op.x, fw.x) * bcov(q.y, 0.0, op.y, fw.y), trim = open;
  if (cas > 0.0) trim = bcov(q.x, -cas, op.x + cas, fw.x) * bcov(q.y, -cas * 0.8, op.y + cas * 1.5, fw.y);
  if (arch) {
    float r = op.x * 0.5; vec2 c = q - vec2(r, op.y - r);
    if (c.y > 0.0) { float a = length(c); open *= clamp((r - a) / fw.x + 0.5, 0.0, 1.0); trim *= clamp((r + cas - a) / fw.x + 0.5, 0.0, 1.0); }
  }
  if (sparse && h.x < 0.22) { open = 0.0; trim = 0.0; }

  // wall around the window
  vec3 c = vec3(0.0); vec2 n = vec2(0.0); float r = 0.8, ao = vFtint.a, glass = 0.0; vec3 emit = vec3(0.0), nw = N; float f0 = 1.0, metal = 0.0;
  vec3 tint = flin(vFtint.rgb), trimC = flin(vFtrim.rgb) * 0.75;
  bool curtain = k == ${SASH.curtain};
  if (trim < 0.999) {
    if (curtain) {
      // opaque spandrel glass between the floors
      c = tint * 0.55; r = 0.09; f0 = 2.6; glass = 0.55;
    } else wallSurf(layer, vFuv, tint, P, dist, c, n, r);
    if (cas == 0.0 && !curtain) ao *= 1.0 - 0.35 * bcov(q.x, -0.05, op.x + 0.05, fw.x) * smoothstep(-0.7, 0.0, q.y) * step(q.y, 0.0);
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
    vec4 A = F_SA[k], Bk = F_SB[k];
    vec3 wc = vec3(0.0), we = vec3(0.0), wn = N; float wr = 0.5, wao = 1.0, wg = 0.0, wf = 1.0, wm = 0.0;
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
      float g = panes(q2, op, A, Bk, top, fw, e, pid);
      vec2 q3 = q2 + s * 0.022;
      float g2 = panes(q3, op, A, Bk, top, fw, e2, pid2);
      vec3 sash = curtain ? trimC : F_SASH[int(vFtrim.a)] * 0.8;
      // ---- glass
      float old = (k >= 1 && k <= 3) || k == 6 || k == 12 ? 1.0 : 0.35;
      vec2 tl = (vec2(fh3(vec3(id * 3.0 + pid2, sd + 5.0)), fh3(vec3(id * 3.0 + pid2 + 9.0, sd + 8.0))) - 0.5) * (0.010 + 0.022 * old);
      float nearK = 1.0 - smoothstep(30.0, 120.0, dist);
      if (old > 0.5) tl += (texture(fNoise, q3 * 0.35 + h.xy * 7.0).rg - 0.5) * 0.045 * nearK;
      vec3 gn = normalize(N + T * tl.x + B * tl.y);
      // ---- room
      float big = use == ${USE.shop} || use == ${USE.lobby} ? 1.0 : 0.0, off = use == ${USE.office} ? 1.0 : 0.0;
      float RW = max(cell.x, big > 0.5 ? 4.8 : off > 0.5 ? 3.2 : 3.1), RH = big > 0.5 ? max(sill + op.y + 0.35, 3.0) : max(sill + op.y + 0.25, 2.6), RD = big > 0.5 ? 6.0 : off > 0.5 ? 6.5 : 4.2;
      vec2 pr = vec2(p.x - cell.x * 0.5 + (h.y - 0.5) * max(0.0, RW - op.x) * 0.7, p.y) + s * (rev + 0.03);
      vec2 tz = vec2(((s.x > 0.0 ? RW : -RW) * 0.5 - pr.x) / (abs(s.x) < 1e-3 ? 1e-3 : s.x), ((s.y > 0.0 ? RH : 0.0) - pr.y) / (abs(s.y) < 1e-3 ? (s.y < 0.0 ? -1e-3 : 1e-3) : s.y));
      float z = clamp(min(min(abs(tz.x), abs(tz.y)), RD), 0.0, RD), d = z / RD;
      vec2 hit = pr + s * z;
      vec2 ruv = vec2(hit.x / (RW * 0.5) * (h.z > 0.5 ? 1.0 : -1.0), hit.y / RH * 2.0 - 1.0) / (1.0 + d) * 0.5 + 0.5;
      float room = use == ${USE.home} ? floor(h.x * 7.99) : off > 0.5 ? 8.0 + floor(h.x * 3.99) : use == ${USE.shop} ? 12.0 + floor(fh1(sd * 0.37 + id.y) * 2.99) : use == ${USE.lobby} ? 15.0 : 7.0;
      float lod = log2(max(max(fw.x, fw.y) / RW * 512.0, 1.0));
      vec3 rc = flin(textureLod(fRooms, vec3(clamp(ruv, 0.004, 0.996), room), lod).rgb) * 4.0;
      if (use == ${USE.shop}) rc = mix(vec3(dot(rc, vec3(0.3, 0.59, 0.11))), rc, 0.5);
      rc *= mix(vec3(1.0), vec3(0.85 + 0.3 * h.w, 1.0, 1.15 - 0.3 * h.w), 0.5);
      vec3 lamp = roomLight(use, h, fh3(vec3(id.y, sd, 7.0))) * fClock.z * mix(big > 0.5 ? 0.3 : 0.14, 1.0, fClock.y);
      vec3 day = vec3(0.92, 1.0, 1.06) * fSunDir.w * (big > 0.5 ? 0.13 : use == ${USE.service} ? 0.03 : 0.085) * exp(-d * 1.5);
      vec3 in_ = rc * (lamp + day);
      // ---- curtains and blinds, a hand's breadth behind the glass
      vec2 qc = q3 + s * 0.09; float cx = abs(qc.x / op.x - 0.5) * 2.0, cy = qc.y / op.y, ca = 0.0; vec3 cc = vec3(0.7, 0.68, 0.62);
      float kc = fh3(vec3(id + 5.0, sd + 31.0)), kd = fh3(vec3(id.yx + 11.0, sd + 37.0)), det = 1.0 - smoothstep(0.004, 0.022, fw.x);
      if (use == ${USE.home}) {
        cc = kd < 0.6 ? vec3(0.74, 0.72, 0.66) : kd < 0.75 ? vec3(0.6, 0.52, 0.4) : kd < 0.85 ? vec3(0.32, 0.35, 0.4) : vec3(0.62, 0.62, 0.6);
        float fold = 1.0 + 0.22 * sin(qc.x * 74.0 + sin(qc.x * 21.0 + kd * 9.0) * 2.0) * det;
        if (kc < 0.30) ca = smoothstep(0.42 + 0.35 * kd, 0.46 + 0.35 * kd, cx + 0.03 * sin(cy * 5.0 + kd * 20.0)), cc *= fold;
        else if (kc < 0.52) { ca = step(1.0 - (0.12 + 0.62 * kd * kd), cy); cc *= 0.9; }
        else if (kc < 0.64) { ca = 0.62; cc = vec3(0.8, 0.79, 0.76) * fold; }
        else if (kc < 0.75) { float bl = abs(fract(qc.y / 0.05) - 0.5) * 2.0, fy = fw.y / 0.05, vis = 1.0 - smoothstep(0.18, 0.5, fy); ca = mix(0.86, smoothstep(0.98, 0.98 - max(0.16, fy * 2.0), bl), vis); cc = vec3(0.68, 0.67, 0.63) * mix(0.85, 1.05 - 0.4 * bl, vis); }
        else if (kc < 0.79) { ca = 1.0; cc *= fold; }
      } else if (off > 0.5) {
        float drop = fh3(vec3(id, sd + 51.0));
        if (kc < 0.55) { float bl = abs(fract(qc.y / 0.035) - 0.5) * 2.0, fy = fw.y / 0.035; ca = step(1.0 - drop * drop * 0.95, cy) * mix(0.88, smoothstep(0.98, 0.98 - max(0.16, fy * 2.0), bl), 1.0 - smoothstep(0.18, 0.5, fy)); cc = vec3(0.62, 0.62, 0.59); }
      } else if (use == ${USE.church}) { ca = 0.96; vec2 gq = floor(qc * vec2(9.0, 7.0)); cc = 0.35 * mix(vec3(0.75, 0.2, 0.12), mix(vec3(0.1, 0.25, 0.75), vec3(0.8, 0.62, 0.15), fh2(gq + 3.0)), fh2(gq)); }
      float ln = dot(lamp, vec3(0.35));
      in_ = mix(in_, cc * (lamp * 0.42 + day * 0.35), ca);
      vec3 ga = cc * ca * 0.4 + 0.006;
      wc = ga; wr = 0.035; wg = 1.0; wn = gn; we = in_ * 0.84; wao = 0.8;
      wf = off > 0.5 || curtain ? 2.0 + 4.5 * step(0.45, fh1(sd * 0.71)) * fh1(sd * 1.37) : 2.1;
      if (curtain) { vec3 gt = mix(vec3(0.62, 0.8, 0.86), vec3(0.8, 0.84, 0.8), fh1(sd * 2.17)); we *= gt * 0.8; wc *= gt; }
      // soft shadow of the frame on whatever is behind it
      // ---- frame
      float inner = g * (1.0 - g2), fr = 1.0 - g;
      if (fr + inner > 0.001) {
        float fb = 1.0 - (1.0 - fr) * (1.0 - inner);
        vec3 fc = sash * mix(1.0, 0.45, inner / max(fb, 1e-3));
        wc = mix(wc, fc, fb); wr = mix(wr, 0.42, fb); wg *= 1.0 - fb; we *= 1.0 - fb; wf = mix(wf, 1.0, fb); wn = normalize(mix(wn, N, fb)); wao = mix(wao, 0.92, fb);
      }
      // the head and the jamb shade the glass
      wao *= 0.55 + 0.45 * smoothstep(0.0, 0.22, op.y - q1.y);
    }
    c = mix(c, wc, open); r = mix(r, wr, open); ao = mix(ao, wao * vFtint.a, open); glass = mix(glass, wg, open); emit = we * open; f0 = mix(f0, wf, open);
    nw = normalize(mix(nw, wn, open));
    // direct sun: does the recess shade this spot?
    float ld = dot(fSunDir.xyz, N);
    if (rev > 0.0 && !side && ld > 0.02) { vec2 ls = vec2(dot(fSunDir.xyz, T), dot(fSunDir.xyz, B)) / ld * rev; vec2 a = q1 + ls; f_sun = mix(1.0, bcov(a.x, 0.0, op.x, 0.03) * bcov(a.y, 0.0, op.y, 0.03), open); }
  }
  if (curtain) {
    // mullions on the cell borders
    float m = max(1.0 - bcov(p.x, 0.035, cell.x - 0.035, fw.x), 0.6 * (1.0 - bcov(p.y, 0.03, cell.y - 0.03, fw.y)));
    c = mix(c, trimC, m); r = mix(r, 0.38, m); glass *= 1.0 - m; emit *= 1.0 - m; f0 = mix(f0, 1.5, m); nw = normalize(mix(nw, N, m));
  }
  f_alb = c; f_nrm = nw; f_rough = max(r, 0.03 + smoothstep(100.0, 900.0, dist) * 0.12); f_ao = ao; f_glass = glass; f_emit = emit; f_f0 = f0; f_metal = metal;
}
#endif

void facadeSurface(vec3 P, vec3 N, vec3 V, float dist) {
  vec3 T = abs(N.y) > 0.9995 ? vec3(1.0, 0.0, 0.0) : normalize(vec3(-N.z, 0.0, N.x)), B = cross(T, N);
  f_emit = vec3(0.0); f_glass = 0.0; f_f0 = 1.0; f_sun = 1.0; f_metal = 0.0;
  #ifdef FAC_GLASS
  windowSurface(P, N, V, T, B, dist);
  #else
  vec2 n; int l = int(vFid.x);
  wallSurf(l, vFuv, flin(vFtint.rgb), P, dist, f_alb, n, f_rough);
  f_nrm = normalize(N * sqrt(max(0.05, 1.0 - dot(n, n))) + T * n.x + B * n.y);
  f_ao = vFtint.a; f_sun = mix(1.0, f_ao, 0.4);
  #endif
  f_alb = clamp(f_alb, 0.0, 0.92);
}
`;
