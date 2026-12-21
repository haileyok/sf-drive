import { TREE_MOTION_GLSL } from "../props-dev/trees";
import { GROUND_GLSL, MOVER_GLSL } from "./movers";
import { FOG_APPLY } from "./fog";

/** Shaders of the picture chain in post.ts. Depth is reversed: 0 = infinitely far. */

const VIEW = /* glsl */ `
precision highp float;
precision highp sampler2D;
varying vec2 vUV;
uniform vec4 proj;   // m00, m11, m22, m32 of the projection without jitter
uniform vec4 size;   // width, height, 1 / width, 1 / height
uniform vec2 jitter; // offset of this frame in NDC
float toZ(float d) { return proj.w / (d - proj.z); }
vec3 viewAt(vec2 uv, float z) { return vec3((uv * 2.0 - 1.0 - jitter) / proj.xy * z, z); }
`;

/**
 * Horizon-based ambient occlusion (r) and short shadows towards the sun (g); b = view depth for the blur. For every second pixel, like the white fields of a chessboard and in the
 * next frame the black ones, packed into a picture half as wide: the blur and the averaging of frames fill in the rest, and it costs a card half as much.
 */
export const AO = VIEW + /* glsl */ `
uniform sampler2D depthMap;
uniform vec4 sun;
uniform vec2 noise;  // number of the frame, and 1 when it is the turn of the black fields
uniform vec2 use;
const float PI = 3.14159265;
float depthAt(vec2 uv) { return texture2DLodEXT(depthMap, uv, 0.0).r; }
vec3 P(vec2 uv) { return viewAt(uv, toZ(max(depthAt(uv), 1e-7))); }
float ign(vec2 p, float n) { p += 5.588238 * n; return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
void main() {
  ivec2 own = min(ivec2(int(gl_FragCoord.x) * 2 + (int(gl_FragCoord.y) + int(noise.y) & 1), int(gl_FragCoord.y)), ivec2(size.xy) - 1);
  vec2 spot = vec2(own) + 0.5, here = spot * size.zw;
  float d = depthAt(here);
  if (d <= 1e-6) { gl_FragColor = vec4(1.0, 1.0, 60000.0, 1.0); return; }
  vec3 p = viewAt(here, toZ(d));
  vec2 px = size.zw;
  // the flatter neighbour on each axis belongs to the same surface
  vec3 l = p - P(here - vec2(px.x, 0.0)), r = P(here + vec2(px.x, 0.0)) - p;
  vec3 b = p - P(here - vec2(0.0, px.y)), t = P(here + vec2(0.0, px.y)) - p;
  vec3 dx = abs(l.z) < abs(r.z) ? l : r, dy = abs(b.z) < abs(t.z) ? b : t;
  vec3 n = normalize(cross(dy, dx));
  vec3 v = normalize(-p);
  if (dot(n, v) < 0.0) n = -n;
  float n1 = ign(spot, noise.x), n2 = ign(spot.yx + 37.0, noise.x + 11.0);
  float ao = 1.0;
  if (use.x > 0.5) {
    const float R = 2.4;
    float reach = min(R * proj.y * 0.5 / p.z, 0.22); // in units of the picture's height
    float sum = 0.0;
    if (reach * size.y > 1.5) {
      for (int s = 0; s < 3; s++) {
        float phi = (float(s) + n1) * PI / 3.0;
        vec2 o = vec2(cos(phi), sin(phi));
        vec3 dir = vec3(o, 0.0), ortho = dir - dot(dir, v) * v, axis = normalize(cross(dir, v));
        vec3 pn = n - axis * dot(n, axis);
        float pl = length(pn), cn = clamp(dot(pn, v) / max(pl, 1e-4), 0.0, 1.0);
        float g = sign(dot(ortho, pn)) * acos(cn);
        for (int k = 0; k < 2; k++) {
          float side = k == 0 ? -1.0 : 1.0;
          float low = cos(g + side * PI * 0.5), hc = low;
          for (int j = 0; j < 5; j++) {
            float q = (float(j) + n2) / 5.0;
            q = q * q + 1.3 / (reach * size.y);
            vec2 uv = here + side * o * q * reach * vec2(size.y * size.z, 1.0);
            vec3 e = P(uv) - p;
            float len = length(e);
            float w = clamp(1.6 - 1.6 * len / R, 0.0, 1.0);
            hc = max(hc, mix(low, dot(e / max(len, 1e-4), v), w));
          }
          float h = g + clamp(side * acos(clamp(hc, -1.0, 1.0)) - g, -PI * 0.5, PI * 0.5);
          sum += pl * (cn + 2.0 * h * sin(g) - cos(2.0 * h - g)) * 0.25;
        }
      }
      ao = clamp(sum / 3.0, 0.03, 1.0);
      ao = pow(ao, 1.15);
      ao = mix(ao, 1.0, smoothstep(250.0, 600.0, p.z));
    }
  }
  float lit = 1.0;
  if (use.y > 0.5 && sun.w > 0.5 && dot(n, sun.xyz) > 0.0 && p.z < 90.0) {
    float len = clamp(p.z * 0.022, 0.12, 0.8);
    vec3 at = p + n * (0.004 + p.z * 0.0012);
    for (int j = 0; j < 14; j++) {
      vec3 q = at + sun.xyz * len * (float(j) + n2) / 14.0;
      if (q.z < 0.1) break;
      vec2 uv = (q.xy * proj.xy / q.z + jitter) * 0.5 + 0.5;
      if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) break;
      float gap = q.z - toZ(max(depthAt(uv), 1e-7));
      if (gap > 0.004 + p.z * 0.0006 && gap < 0.12 + len * 0.35) { lit = 0.0; break; }
    }
    lit = mix(lit, 1.0, smoothstep(55.0, 90.0, p.z));
  }
  gl_FragColor = vec4(ao, lit, p.z, 1.0);
}`;

export const AO_BLUR = VIEW + /* glsl */ `
uniform sampler2D aoMap; uniform sampler2D depthMap;
uniform float black; // 1: this time the black fields are there
void main() {
  ivec2 t = ivec2(gl_FragCoord.xy), last = textureSize(aoMap, 0) - 1;
  float d = texelFetch(depthMap, t, 0).r, z = d <= 1e-6 ? 60000.0 : toZ(d), dz = max(fwidth(z), z * 0.0015), w = 1e-5;
  vec2 sum = vec2(1e-5);
  if (d <= 1e-6) { gl_FragColor = vec4(1.0, 1.0, z, 1.0); return; }
  for (int j = -2; j <= 2; j++) {
    int y = t.y + j, odd = y + int(black) & 1, first = (t.x - odd >> 1) - 1;
    if (y < 0 || y > last.y) continue;
    for (int i = first; i < first + 4; i++) {
      if (i < 0 || i > last.x) continue;
      vec2 o = vec2(float(i * 2 + odd - t.x), float(j));
      vec4 s = texelFetch(aoMap, ivec2(i, y), 0);
      // a leaf or a wire may have no neighbour of its own depth: then all of them count a little
      float k = exp(-dot(o, o) * 0.22) * (exp(-abs(s.b - z) / (dz * (1.0 + length(o)) + 0.004)) + 1e-3);
      sum += s.rg * k; w += k;
    }
  }
  gl_FragColor = vec4(sum / w, z, 1.0);
}`;

/**
 * What roads and pavements mirror after dark, and when it's wet: one ray per pixel of ground through the depth buffer, spread as rough as the ground is,
 * so shop windows, traffic lights and tail lamps lie on it as long soft streaks. APPLY lets neighbours share their rays, the averaging of frames adds them up.
 * Alpha: 1 where there is ground, and nothing else is written elsewhere.
 */
export const SHEEN = VIEW + /* glsl */ `
uniform sampler2D sceneMap; uniform sampler2D depthMap;
uniform vec4 sheen;  // strength (0: off), number of the frame, how much lighter the picture is shown than the scene is
uniform vec3 up;     // the world's up as the camera sees it
${GROUND_GLSL}
float ign(vec2 p, float n) { p += 5.588238 * n; return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
float dice(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec3 spot(ivec2 t) { return viewAt((vec2(t) + 0.5) * size.zw, toZ(max(texelFetch(depthMap, t, 0).r, 1e-7))); }
vec3 mirrored(float rough) {
  ivec2 t = ivec2(gl_FragCoord.xy), last = ivec2(size.xy) - 1;
  vec3 p = spot(t);
  if (p.z > 160.0) return vec3(0.0);
  vec3 l = p - spot(max(t - ivec2(1, 0), ivec2(0))), r = spot(min(t + ivec2(1, 0), last)) - p, b = p - spot(max(t - ivec2(0, 1), ivec2(0))), o = spot(min(t + ivec2(0, 1), last)) - p;
  vec3 N = normalize(cross(abs(b.z) < abs(o.z) ? b : o, abs(l.z) < abs(r.z) ? l : r)), V = normalize(-p);
  if (dot(N, V) < 0.0) N = -N;
  if (dot(N, up) < 0.93) return vec3(0.0);
  // a facet of the surface that the eye can see (Heitz 2018)
  float a = max(rough * rough, 0.012), u1 = fract(ign(gl_FragCoord.xy, 0.0) + sheen.y * 0.618034), u2 = fract(dice(gl_FragCoord.xy) + sheen.y * 0.754878), u3 = fract(dice(gl_FragCoord.yx + 91.0) + sheen.y * 0.569840);
  vec3 T = normalize(cross(N, V) + vec3(1e-5, 0.0, 0.0)), B = cross(T, N);
  vec3 h = normalize(vec3(a * dot(V, T), a * dot(V, B), dot(V, N)));
  vec3 t1 = normalize(vec3(-h.y, h.x, 0.0) + vec3(1e-6, 0.0, 0.0)), t2 = cross(h, t1);
  float q = sqrt(u1), f = 6.2831853 * u2, x = q * cos(f), y = q * sin(f), k = 0.5 * (1.0 + h.z);
  y = (1.0 - k) * sqrt(max(0.0, 1.0 - x * x)) + k * y;
  vec3 m = x * t1 + y * t2 + sqrt(max(0.0, 1.0 - x * x - y * y)) * h;
  vec3 H = normalize(a * m.x * T + a * m.y * B + max(m.z, 0.0) * N), R = reflect(-V, H);
  float nl = dot(R, N);
  if (nl <= 0.01) return vec3(0.0);
  float fr = 0.04 + 0.96 * pow(1.0 - clamp(dot(V, H), 0.0, 1.0), 5.0), g = 2.0 * nl / (nl + sqrt(a * a + (1.0 - a * a) * nl * nl));
  float s = 0.22 * (0.7 + 0.42 * u3), was = 0.0;
  vec3 from = p + N * (0.012 + p.z * 0.0015);
  for (int i = 0; i < 16; i++) {
    vec3 e = from + R * s;
    if (e.z < 0.15) break;
    vec2 uv = (e.xy * proj.xy / e.z + jitter) * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) break;
    float d = texelFetch(depthMap, ivec2(uv * size.xy), 0).r, gap = e.z - toZ(max(d, 1e-7));
    if (gap > 0.0 && gap < 0.4 + 0.45 * s) {
      float lo = was, hi = s;
      for (int j = 0; j < 4; j++) {
        float c = 0.5 * (lo + hi); vec3 w = from + R * c; vec2 z = (w.xy * proj.xy / w.z + jitter) * 0.5 + 0.5;
        if (w.z > toZ(max(texelFetch(depthMap, ivec2(z * size.xy), 0).r, 1e-7))) { hi = c; uv = z; } else lo = c;
      }
      vec2 rim = min(uv, 1.0 - uv);
      vec3 c = max(texelFetch(sceneMap, ivec2(uv * size.xy), 0).rgb, 0.0);
      // few rays of rough ground find a lamp: each may bring a few times what the picture can show, or it sparkles
      float most = mix(3.0, min(3.0, 2.5 / max(sheen.z, 1e-3)), smoothstep(0.12, 0.35, rough));
      return c * min(1.0, most / max(max(c.r, max(c.g, c.b)), 1e-4)) * fr * g * smoothstep(0.0, 0.06, min(rim.x, rim.y));
    }
    was = s; s *= 1.42;
  }
  return vec3(0.0);
}
void main() {
  float a = texelFetch(sceneMap, ivec2(gl_FragCoord.xy), 0).a;
  gl_FragColor = a > 1.0 && a < 1.75 ? vec4(mirrored(unpackGround(a).y), 1.0) : vec4(0.0);
}`;

/**
 * Alpha of the scene = share of ambient light: occlusion takes that part, contact shadows take the rest. Then what the ground mirrors (SHEEN) is added.
 */
export const APPLY = VIEW + /* glsl */ `
uniform sampler2D sceneMap; uniform sampler2D aoMap; uniform sampler2D sheenMap;
uniform vec4 sheen;  // strength (0: off), number of the frame, how much lighter the picture is shown than the scene is
${TREE_MOTION_GLSL}${MOVER_GLSL}${GROUND_GLSL}${FOG_APPLY}
/** The rays of the pixels around this one, bright ones held back so that a single hit on a lamp doesn't sparkle. A mirror keeps to itself, rough ground looks further. */
vec3 shared(float rough, float z) {
  ivec2 t = ivec2(gl_FragCoord.xy), last = ivec2(size.xy) - 1;
  float turn = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))) + sheen.y * 0.618034), wide = clamp(rough * 16.0 - 0.6, 1.0, 6.5) * size.y / 1080.0;
  vec4 sum = vec4(0.0);
  for (int i = 0; i < 12; i++) {
    float f = turn + float(i) * 2.3999632, q = sqrt((float(i) + 0.35) / 12.0) * wide;
    ivec2 o = clamp(t + ivec2(round(vec2(cos(f), 1.7 * sin(f)) * q)), ivec2(0), last);
    vec4 c = texelFetch(sheenMap, o, 0);
    if (c.a < 0.5) continue;
    float w = exp(-abs(texelFetch(aoMap, o, 0).b - z) / (0.06 * z + 0.05)) / (1.0 + max(2.5, 0.6 * sheen.z) * max(c.r, max(c.g, c.b)));
    sum += vec4(c.rgb, 1.0) * w;
  }
  return sum.rgb / max(sum.a, 1e-4);
}
void main() {
  vec4 c = texelFetch(sceneMap, ivec2(gl_FragCoord.xy), 0); vec3 a = texture2D(aoMap, vUV).rgb;
  float amb = c.a > 1.75 ? moverAmbient(c.a) : c.a > 1.0 ? unpackGround(c.a).x : unpackMotion(c.a).z;
  // light that bounces between nearby surfaces keeps corners of bright walls from going black
  vec3 hue = clamp(c.rgb / max(max(c.r, max(c.g, c.b)), 1e-4), 0.0, 1.0) * 0.55;
  vec3 ao = max(vec3(a.r), ((a.r * (2.0404 * hue - 0.3324) + (-4.7951 * hue + 0.6417)) * a.r + (2.7552 * hue + 0.6903)) * a.r);
  float direct = a.b > 50000.0 ? 0.0 : 1.0 - amb;
  vec3 k = 1.0 - amb * (1.0 - clamp(ao, 0.0, 1.0)) - direct * (1.0 - a.g) * 0.85;
  vec3 lit = max(c.rgb, 0.0) * k;
  if (fogUse.y > 0.0) lit *= 1.0 - 0.82 * direct * (1.0 - fogShade(vUV, a.b));
  if (sheen.x > 0.0 && c.a > 1.0 && c.a < 1.75) lit += shared(unpackGround(c.a).y, a.b) * sheen.x;
  if (fogUse.x > 0.0) { vec4 f = fogAt(a.b); lit = lit * f.a + f.rgb; }
  gl_FragColor = vec4(min(lit, vec3(500.0)), c.a); // moving trees: on to the averaging
}`;

export const TAA = VIEW + /* glsl */ `
uniform sampler2D sceneMap; uniform sampler2D depthMap; uniform sampler2D historyMap; uniform sampler2D moverMap; uniform sampler2D rawMap;
uniform mat4 invRotProj; uniform mat4 prevRotProj;
uniform vec3 moved; uniform float blend; uniform float settle;
uniform float bright; // how much lighter the picture is shown than the scene is
uniform vec4 full;   // the finished picture's width and height, and 1 / them: it may be larger than the scene (size)
${TREE_MOTION_GLSL}${MOVER_GLSL}
vec3 toY(vec3 c) { return vec3(dot(c, vec3(0.25, 0.5, 0.25)), 0.5 * (c.r - c.b), dot(c, vec3(-0.25, 0.5, -0.25))); }
vec3 toRgb(vec3 c) { float t = c.x - c.z; return vec3(t + c.y, c.x + c.z, t - c.y); }
// One bright pixel must not win over its neighbours. "Bright" and all limits below are meant as the picture will be shown: at night it is made thirty
// times lighter than the scene, and what would be nothing by day stays behind as a ghost.
vec3 squash(vec3 c) { c *= bright; return c / (1.0 + max(c.r, max(c.g, c.b))); }
vec3 unsquash(vec3 c) { return c / (max(1.0 - max(c.r, max(c.g, c.b)), 2e-3 / bright) * bright); }
/** Distance of a moving thing for the next frame, below 0; its last bit says whether it moved by more than half a pixel. */
float packGone(float z, bool fast) { return -unpackHalf2x16((packHalf2x16(vec2(z, 0.0)) & 0xfffeu) | (fast ? 1u : 0u)).x; }
bool wasFast(float a) { return a < 0.0 && (packHalf2x16(vec2(-a, 0.0)) & 1u) == 1u; }
vec3 around;                                                               // the last picture round the same point, averaged
vec3 bicubic(vec2 uv) {
  vec2 S = vec2(textureSize(historyMap, 0)), T = 1.0 / S;                  // for one frame after a change of resolution it's another size
  vec2 p = uv * S, c = floor(p - 0.5) + 0.5, f = p - c, f2 = f * f, f3 = f2 * f;
  vec2 w0 = -0.5 * f3 + f2 - 0.5 * f, w1 = 1.5 * f3 - 2.5 * f2 + 1.0, w3 = 0.5 * f3 - 0.5 * f2, w2 = 1.0 - w0 - w1 - w3;
  vec2 w12 = w1 + w2, t0 = (c - 1.0) * T, t3 = (c + 2.0) * T, t12 = (c + w2 / w12) * T;
  vec3 h0 = texture2D(historyMap, vec2(t12.x, t0.y)).rgb, h1 = texture2D(historyMap, vec2(t0.x, t12.y)).rgb, h2 = texture2D(historyMap, t12).rgb;
  vec3 h3 = texture2D(historyMap, vec2(t3.x, t12.y)).rgb, h4 = texture2D(historyMap, vec2(t12.x, t3.y)).rgb;
  around = (squash(h0) + squash(h1) + squash(h2) + squash(h3) + squash(h4)) * 0.2;
  vec4 s = vec4(h0, 1.0) * w12.x * w0.y + vec4(h1, 1.0) * w0.x * w12.y + vec4(h2, 1.0) * w12.x * w12.y + vec4(h3, 1.0) * w3.x * w12.y + vec4(h4, 1.0) * w12.x * w3.y;
  return max(s.rgb / s.a, 0.0);
}
void main() {
  // The scene's pixels around this one of the finished picture; "here": from its middle to the spot the nearest of them has looked at.
  // In whole numbers: as vUV * size every second column came out wrong beyond 1024, where numbers of 16 bits have no halves left.
  ivec2 few = ivec2(size.xy + 0.5), many = ivec2(full.xy + 0.5) * 2, last0 = few - 1, p2 = (ivec2(gl_FragCoord.xy) * 2 + 1) * few, i0 = p2 / many;
  vec2 here = 0.5 - vec2(p2 - i0 * many) / vec2(many) - jitter * 0.5 * size.xy;
  float dense = full.x * full.y * size.z * size.w;                          // pixels of the picture per pixel of the scene
  vec3 m1 = vec3(0.0), m2 = vec3(0.0), sum = vec3(0.0), sharp = vec3(0.0), lo = vec3(1e9), hi = vec3(-1e9);
  float ws = 0.0, vs = 1e-5, near = 0.0; ivec2 at = ivec2(0);
  for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
    ivec2 t = clamp(i0 + ivec2(i, j), ivec2(0), last0);
    vec3 c = toY(squash(texelFetch(sceneMap, t, 0).rgb));
    float dep = texelFetch(depthMap, t, 0).r; if (dep > near) { near = dep; at = t; }
    m1 += c; m2 += c * c; lo = min(lo, c); hi = max(hi, c);
    vec2 q = vec2(float(i), float(j)) + here; float d2 = dot(q, q), w = exp(-2.3 * d2), v = exp(-2.3 * dense * d2);
    sum += c * w; ws += w;
    sharp += c * v; vs += v;
  }
  vec3 cur = sum / ws;
  if (blend > 0.99) { gl_FragColor = vec4(unsquash(max(toRgb(cur), 0.0)), near <= 1e-6 ? 60000.0 : clamp(toZ(near), 0.01, 60000.0)); return; }
  // where was this point in the last frame?
  vec2 ndc = vUV * 2.0 - 1.0;
  vec4 far = invRotProj * vec4(ndc, proj.z + proj.w, 1.0); // a point one metre deep
  vec3 ray = far.xyz / far.w;
  float mark = texelFetch(sceneMap, at, 0).a; int mover = moverId(mark);
  vec3 last = near <= 1e-6 ? ray * 50000.0 : ray * toZ(near) + moved;
  if (mover > 0 && mover < 1024) {                                            // a car, or a person of their own: where was this point of it?
    vec4 p = vec4(ray * toZ(near), 1.0);
    last = vec3(dot(texelFetch(moverMap, ivec2(mover, 0), 0), p), dot(texelFetch(moverMap, ivec2(mover, 1), 0), p), dot(texelFetch(moverMap, ivec2(mover, 2), 0), p));
  }
  vec4 old = prevRotProj * vec4(last, 1.0);
  vec2 was = old.xy / old.w * 0.5 + 0.5;
  if (mover == 0) was -= unpackMotion(mark).xy * full.zw;           // leaves in the wind
  else if (mover >= 1024) was -= crowdMotion(texelFetch(rawMap, at, 0)); // somebody in the crowd: from the picture before its light was finished
  float a = blend;
  if (was.x < 0.0 || was.y < 0.0 || was.x > 1.0 || was.y > 1.0 || old.w <= 0.0) a = 1.0;
  // What was there in the last frame: alpha holds its distance, below 0 where it was something that moves.
  ivec2 S = textureSize(historyMap, 0), q0 = clamp(ivec2(floor(was * vec2(S) - 0.5)), ivec2(0), S - 2);
  vec4 past = vec4(texelFetch(historyMap, q0, 0).a, texelFetch(historyMap, q0 + ivec2(1, 0), 0).a,
    texelFetch(historyMap, q0 + ivec2(0, 1), 0).a, texelFetch(historyMap, q0 + ivec2(1, 1), 0).a);
  // What a car has just uncovered, or just covered, has no past: its old picture would stay behind as a ghost. The edge of a moving thing
  // lies between texels of both kinds: there it's enough that one of the four was its own.
  float there = texelFetch(historyMap, clamp(ivec2(was * vec2(S)), ivec2(0), S - 1), 0).a, speed = length((was - vUV) * full.xy);
  bool own = mover > 0 ? min(min(past.x, past.y), min(past.z, past.w)) < 0.0 : there > 0.0;
  // Only what stands or crawls keeps a part of it: its edge changes hands from frame to frame.
  if (!own) a = max(a, (mover > 0 ? speed > 0.5 : wasFast(there)) ? 1.0 : 0.65);
  // The same when it's us who move: something nearer stood in front of this point. Only when it has really been passed, by more than a pixel
  // or two: leaves and wires are found at another distance in every frame.
  if (mover == 0 && old.w > 0.0) {
    float front = max(max(abs(past.x), abs(past.y)), max(abs(past.z), abs(past.w)));
    if (front < old.w * 0.92 - 0.1) {
      float passed = length(moved) * 0.5 * proj.x * full.x * (1.0 / max(front, 0.1) - 1.0 / old.w);
      a = max(a, smoothstep(0.8, 3.0, passed));
    }
  }
  vec3 h = toY(squash(bicubic(was)));
  m1 /= 9.0;
  vec3 sd = sqrt(max(m2 / 9.0 - m1 * m1, 0.0));
  vec3 ext = sd * mix(1.9, 1.1, clamp(speed * 0.2, 0.0, 1.0)) + 0.002;
  vec3 c0 = max(m1 - ext, lo - 0.002), c1 = min(m1 + ext, hi + 0.002);
  // pull the old colour towards the middle of what's here now, not just to the nearest limit
  vec3 mid = 0.5 * (c0 + c1), e = 0.5 * (c1 - c0) + 1e-5, d = h - mid, u = abs(d / e);
  float k = max(u.x, max(u.y, u.z));
  if (k > 1.0) h = mid + d / k;
  // The shadow of a passing car, a lamp that goes on: the whole neighbourhood has become lighter or darker, not just this spot of it.
  float turned = abs(toY(around).x - m1.x) / (sd.x + 0.012 + 0.04 * m1.x);
  a = max(a, 0.4 * smoothstep(1.4, 2.6, turned));
  // in motion old frames are gone after a tenth of a second, however few there are in a second
  a = max(a, settle * clamp(speed * 0.5, 0.0, 1.0));
  // Larger than the scene: only a sample close to this very pixel says much about it, and counts for that much. What has no past takes the soft look.
  float soft = smoothstep(0.12, 0.6, a), trust = clamp(vs * 2.3 * dense / 3.14159, 0.0, 1.6);
  cur = mix(sharp / vs, cur, soft); a = min(1.0, a * mix(trust, 1.0, soft));
  float z = near <= 1e-6 ? 60000.0 : clamp(toZ(near), 0.01, 60000.0);
  gl_FragColor = vec4(unsquash(max(toRgb(mix(h, cur, a)), 0.0)), mover > 0 ? packGone(z, speed > 0.5) : z);
}`;

export const DOWN = /* glsl */ `
precision highp float;
varying vec2 vUV;
uniform sampler2D src; uniform vec2 texel; uniform float first;
vec4 tap(float x, float y) {
  vec3 c = texture2D(src, vUV + vec2(x, y) * texel).rgb;
  float w = 1.0 / (1.0 + dot(c, vec3(0.2126, 0.7152, 0.0722)) * first);
  return vec4(c, 1.0) * w;
}
void main() {
  vec4 s = 0.125 * (tap(-1.0, -1.0) + tap(1.0, -1.0) + tap(-1.0, 1.0) + tap(1.0, 1.0));
  s += 0.125 * tap(0.0, 0.0);
  s += 0.0625 * (tap(0.0, -2.0) + tap(-2.0, 0.0) + tap(2.0, 0.0) + tap(0.0, 2.0));
  s += 0.03125 * (tap(-2.0, -2.0) + tap(2.0, -2.0) + tap(-2.0, 2.0) + tap(2.0, 2.0));
  gl_FragColor = vec4(s.rgb / max(s.a, 1e-4), 1.0);
}`;

export const UP = /* glsl */ `
precision highp float;
varying vec2 vUV;
uniform sampler2D src; uniform vec2 texel; uniform float amount;
void main() {
  vec3 s = texture2D(src, vUV).rgb * 4.0;
  s += (texture2D(src, vUV + vec2(texel.x, 0.0)).rgb + texture2D(src, vUV - vec2(texel.x, 0.0)).rgb + texture2D(src, vUV + vec2(0.0, texel.y)).rgb + texture2D(src, vUV - vec2(0.0, texel.y)).rgb) * 2.0;
  s += texture2D(src, vUV + texel).rgb + texture2D(src, vUV - texel).rgb + texture2D(src, vUV + vec2(texel.x, -texel.y)).rgb + texture2D(src, vUV + vec2(-texel.x, texel.y)).rgb;
  gl_FragColor = vec4(s / 16.0 * amount, 1.0);
}`;

/** Exposure, glare, a film-like curve (AgX), light sharpening, grain. */
export const FINAL = /* glsl */ `
precision highp float;
varying vec2 vUV;
uniform sampler2D sceneMap; uniform sampler2D bloomMap;
uniform vec4 size; uniform sampler2D exposureMap; uniform float glare; uniform float seed; uniform float night; uniform sampler2D cells; uniform float even;
vec3 agx(vec3 c) {
  // AgX by Troy Sobotka; polynomial fit by Benjamin Wrensch (MIT)
  const mat3 IN = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992, 0.878468636469772, 0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  const mat3 OUT = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368, 1.15190312990417, -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
  c = IN * c;
  c = clamp((log2(max(c, 1e-10)) + 12.47393) / 16.5, 0.0, 1.0);
  vec3 x2 = c * c, x4 = x2 * x2;
  c = 15.5 * x4 * x2 - 40.14 * x4 * c + 31.96 * x4 - 6.868 * x2 * c + 0.4298 * x2 + 0.1191 * c - 0.00232;
  // the curve alone is a flat negative; a print has more contrast and colour
  float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
  c = pow(max(c, 0.0), vec3(1.22));
  c = l + (c - l) * 1.0;
  float l2 = dot(c, vec3(0.2126, 0.7152, 0.0722));
  c = max(l2 + (c - l2) * mix(1.08, 1.2, night), 0.0);  // the print below adds colour of its own
  c = clamp(OUT * c, 0.0002, 0.9998); // already encoded for the display
  // The curve keeps room for light six stops above grey. A street in the sun has two and a half: white walls came out as grey 200 of 255, the deepest shade as 35,
  // and everything lay behind a veil. So the print is steeper around the middle and runs out softly at both ends; less at night, when lamps use the room.
  c = pow(c / (1.0 - c), vec3(mix(1.5, 1.25, night))) * mix(1.33, 1.227, night);
  return c / (1.0 + c);
}
vec3 at(vec2 o) { return max(texture2D(sceneMap, vUV + o * size.zw).rgb, 0.0); }
float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
/** Mean brightness (log2) of what lies around in the picture and is lit about like this spot, l: the sunny wall doesn't count for the shade beside it. */
float around(float l) {
  vec2 p = vUV * vec2(textureSize(cells, 0)) - 0.5; ivec2 o = ivec2(floor(p)), m = textureSize(cells, 0) - 1; float s = 0.0, n = 1e-5;
  for (int j = -1; j <= 2; j++) for (int i = -1; i <= 2; i++) {
    vec2 d = vec2(o + ivec2(i, j)) - p; float v = texelFetch(cells, clamp(o + ivec2(i, j), ivec2(0), m), 0).r, k = max(0.0, 1.0 - dot(d, d) * 0.25), w = k * k * exp(-(v - l) * (v - l) * 0.16);
    s += v * w; n += w;
  }
  return n > 2e-5 ? s / n : l;
}
void main() {
  vec3 c = at(vec2(0.0));
  // sharpen what the averaging of frames softened, on brightness only and never beyond the neighbours
  vec3 a = at(vec2(0.0, -1.0)), b = at(vec2(-1.0, 0.0)), d = at(vec2(1.0, 0.0)), e = at(vec2(0.0, 1.0));
  vec3 L = vec3(0.2126, 0.7152, 0.0722);
  float l = dot(c, L), la = dot(a, L), lb = dot(b, L), ld = dot(d, L), le = dot(e, L);
  float lo = min(l, min(min(la, lb), min(ld, le))), hi = max(l, max(max(la, lb), max(ld, le)));
  float s = clamp(l + (l - 0.25 * (la + lb + ld + le)) * 0.55, lo, hi);
  c *= s / max(l, 1e-5);
  vec3 g = texture2D(bloomMap, vUV).rgb / 4.0;
  c = mix(c, g, glare);
  vec2 q = (vUV - 0.5) * vec2(size.x * size.w, 1.0);
  c *= 1.0 / pow(1.0 + dot(q, q) * 0.16, 2.0); // a lens lets less light into the corners
  vec4 film = texelFetch(exposureMap, ivec2(0), 0);
  // an eye looks into the shade and at the sunny wall one after the other: each part of the picture gets a little of its own exposure
  float off = around(log2(max(dot(c, L), 1e-5))) - log2(max(film.a, 1e-5));
  c *= exp2(-clamp(off, -5.0, 5.0) * even);
  c = agx(c * film.r * vec3(film.g, 1.0, film.b));
  float n = hash(gl_FragCoord.xy + seed * 113.0) + hash(gl_FragCoord.yx + seed * 71.0 + 19.0) - 1.0;
  c += n * mix(0.006, 0.011, night) * (1.0 - 0.6 * dot(c, L)) + (hash(gl_FragCoord.xy + 7.0) - 0.5) / 255.0;
  gl_FragColor = vec4(c, 1.0);
}`;
