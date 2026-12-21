import { Constants } from "@babylonjs/core/Engines/constants";
import type { Engine } from "@babylonjs/core/Engines/engine";
import "@babylonjs/core/Engines/Extensions/engine.multiRender";
import type { RenderTargetWrapper } from "@babylonjs/core/Engines/renderTargetWrapper";
import type { Effect } from "@babylonjs/core/Materials/effect";
import { EffectRenderer, EffectWrapper } from "@babylonjs/core/Materials/effectRenderer";
import { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import type { InternalTexture } from "@babylonjs/core/Materials/Textures/internalTexture";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "./env";
import type { HeightMeta } from "./heights";
import { renew } from "./net";
import type { Sky } from "./sky";

/**
 * The light that doesn't come straight from the sun, for every spot of the streets around: how much of the sky it sees and which part, and what the sunlit
 * walls and streets around throw on it, with their colour. A block of points, 6 m apart and in six layers over the ground, moves along with the viewer.
 * For each of them the card follows 64 rays through a map of all heights (2 m, houses included); what they hit is lit by the sun, if no house stands
 * in its way (`shade`: up to which height every spot lies in the shadow), and by the light this field had there before, so that light goes on from wall to wall.
 * A few thousand points a frame: all of them within a second.
 *
 * A point holds, for each colour, the mean light from all around and its direction (three times four numbers: the slices 0..5, 6..11 and 12..17).
 */
export const FIELD_CELL = 6, FIELD_N = 256, FIELD_LAYERS = 6;
/** Points of a square that is worked out at once, and how many squares the block is wide. */
const SIDE = 32, SQUARES = FIELD_N / SIDE, SQUARE_M = SIDE * FIELD_CELL;
/** Metres from the viewer at which the field gives way to the simpler estimate (cityLight.ts), and where it ends. */
export const FIELD_FADE = 470, FIELD_END = 570;
/** By day; at dusk the blue stays. */
export const SKY_CALM = 0.32;
const SHADE_STEP = 4, STRIPS = 24;

/** Shared with the materials. Layers lie 1, 3, 7, 18, 42 and 96 m over the ground. */
export const FIELD_GLSL = /* glsl */ `
float fieldLayer(float h) { return clamp(log(max(h - 1.0, 0.0) / 1.5 + 1.0) * 1.2005918, 0.0, ${(FIELD_LAYERS - 1).toFixed(1)}); }
/** One colour: k.x the mean light from all around, k.yzw its mean direction. What a surface facing n gets of it, irradiance over pi. */
float fieldShare(vec4 k, vec3 n) {
  float l = length(k.yzw), r = min(l / max(k.x, 1e-6), 0.98);
  float q = 0.5 + 0.5 * dot(k.yzw, n) / max(l, 1e-6), p = 1.0 + 2.0 * r, a = (1.0 - r) / (1.0 + r);
  return k.x * (a + (1.0 - a) * (p + 1.0) * pow(max(q, 1e-4), p));
}
/** The sky is worked out at three wavelengths, which makes its light bluer than that of a real one over a city by the sea (12,000 to 15,000 K): k of it goes. */
vec3 skyCalm(vec3 c, float k) { return mix(c, vec3(dot(c, vec3(0.2126, 0.7152, 0.0722))), k * smoothstep(1.3, 2.4, c.b / max(c.r, 1e-6))); }
vec3 fieldLight(highp sampler3D field, vec2 xz, float h, vec3 n) {
  vec3 q = vec3(xz / ${(FIELD_CELL * FIELD_N).toFixed(1)}, (fieldLayer(h) + 0.5) / ${(FIELD_LAYERS * 3).toFixed(1)});
  return vec3(fieldShare(textureLod(field, q, 0.0), n), fieldShare(textureLod(field, q + vec3(0.0, 0.0, 1.0 / 3.0), 0.0), n), fieldShare(textureLod(field, q + vec3(0.0, 0.0, 2.0 / 3.0), 0.0), n));
}`;

const LAND = /* glsl */ `
precision highp float; precision highp int; precision highp usampler2D; precision highp sampler3D; precision highp sampler2D; precision highp samplerCube;
uniform usampler2D tops;   // height of the ground and of whatever stands there, the smaller levels hold the highest of their part
uniform vec4 land;         // west and south edge, metres of a step of height, height zero
uniform vec2 most;         // width and height in cells
/** ground and top at a place, over cells of 2 m * 2^level */
vec2 topAt(vec2 p, int level) {
  ivec2 c = ivec2(clamp((p - land.xy) * 0.5 + 0.5, vec2(0.0), most - 1.0)) >> level;
  return vec2(texelFetch(tops, min(c, textureSize(tops, level) - 1), level).xy) * land.z + land.w;
}`;

/** Up to which height each spot lies in the shadow of the sun or the moon. */
const SHADE = LAND + /* glsl */ `
uniform vec3 sunDir;
void main() {
  vec2 p = land.xy + gl_FragCoord.xy * ${SHADE_STEP.toFixed(1)};
  float w = max(length(sunDir.xz), 1e-3), rise = sunDir.y / w, m = -100.0, t = 2.0; vec2 s = sunDir.xz / w;
  for (int i = 0; i < 60; i++) {
    float far = max(2.0, t * 0.1);
    m = max(m, topAt(p + s * t, int(log2(far * 0.5))).y - t * rise);
    if (t * rise > 380.0 || t > 2600.0) break;
    t += far;
  }
  gl_FragColor = vec4(m, 0.0, 0.0, 1.0);
}`;

const RAYS = 64;
const TRACE = /* glsl */ `
#extension GL_EXT_draw_buffers : require
precision highp float;
layout(location = 0) out vec4 glFragData[3];
` + LAND + FIELD_GLSL + /* glsl */ `
uniform sampler2D shade; uniform sampler3D field; uniform samplerCube skyCube; uniform sampler2D aerial;
uniform vec4 square;       // first cell of the square, how much of the new light is taken, how much of the sky's blue goes
uniform vec3 sunDir; uniform vec3 sunE; uniform vec4 rect;
const float HIGH[6] = float[6](1.0, 2.95, 7.44, 17.75, 41.48, 96.05);
float sunlit(vec2 p, float y) { return smoothstep(-1.5, 1.5, y - texture(shade, (p - land.xy) / (most * 2.0)).r); }
/** Light that comes from where a ray ends. */
vec3 seen(vec3 a, vec3 d) {
  float t = 1.2, was = 0.0; bool hit = false; int level = 0;
  for (int i = 0; i < 40; i++) {
    vec3 q = a + d * t;
    if (q.y > 330.0 || t > 900.0) break;
    float far = max(2.0, t * 0.13);
    level = max(0, int(log2(far * 0.5)) - 1);
    if (q.y < topAt(q.xz, level).y) { hit = true; break; }
    was = t; t += far;
  }
  if (!hit) return skyCalm(textureLod(skyCube, vec3(d.x, max(d.y, 0.02), d.z), 3.0).rgb, square.w);
  float lo = was, hi = t;
  for (int i = 0; i < 4; i++) { float m = 0.5 * (lo + hi); vec3 q = a + d * m; if (q.y < topAt(q.xz, 0).y) hi = m; else lo = m; }
  vec3 q = a + d * hi, o = a + d * lo; vec2 c = topAt(q.xz, 0);
  vec3 alb = texture(aerial, (q.xz - rect.xy) * rect.zw, 3.0).rgb; alb = clamp(alb * alb * 0.85, 0.05, 0.34);
  vec3 n = vec3(0.0, 1.0, 0.0); float up = 1.0;
  if (c.y - c.x > 0.8 && o.y < c.y) {                                    // a wall
    vec2 g = vec2(topAt(q.xz - vec2(2.0, 0.0), 0).y - topAt(q.xz + vec2(2.0, 0.0), 0).y, topAt(q.xz - vec2(0.0, 2.0), 0).y - topAt(q.xz + vec2(0.0, 2.0), 0).y);
    if (dot(g, d.xz) > -0.3 * length(g)) g = -d.xz;
    n = vec3(normalize(g + 1e-5), 0.0).xzy; alb = vec3(0.40, 0.37, 0.335); up = 0.0;
  } else q.y = c.y;
  vec3 out_ = q + n * (up > 0.5 ? 0.6 : 3.0);
  vec3 light = sunE * max(dot(n, sunDir), 0.0) * sunlit(out_.xz, out_.y + up);
  light += fieldLight(field, out_.xz, out_.y - topAt(out_.xz, 0).x, n);
  return alb * light;
}
void main() {
  ivec2 at = ivec2(gl_FragCoord.xy); int layer = at.x / ${SIDE};
  vec2 cell = square.xy + vec2(at.x - layer * ${SIDE}, at.y) + 0.5, mid = cell * ${FIELD_CELL.toFixed(1)}, p = mid;
  // the point stands wherever in its cell there is the most room
  float best = 1e9;
  for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) { vec2 q = mid + vec2(float(i), float(j)) * 2.0, c = topAt(q, 0); float v = c.y - c.x + 0.1 * float(i * i + j * j); if (v < best) { best = v; p = q; } }
  vec2 c = topAt(p, 0);
  vec3 a = vec3(p.x, c.x + HIGH[layer], p.y);
  ivec3 mine = ivec3(ivec2(mod(cell, ${FIELD_N.toFixed(1)})), layer);
  vec4 R = vec4(0.0), G = vec4(0.0), B = vec4(0.0);
  if (a.y < c.y) {                                                        // all of it inside a house: whatever the points beside it have
    float n = 0.0;
    for (int i = 0; i < 4; i++) {
      ivec2 o = ivec2(i < 2 ? i * 2 - 1 : 0, i < 2 ? 0 : i * 2 - 5); ivec3 q = ivec3((mine.xy + o) & ${FIELD_N - 1}, layer);
      vec4 r = texelFetch(field, q, 0);
      if (r.x <= 0.0) continue;
      R += r; G += texelFetch(field, q + ivec3(0, 0, ${FIELD_LAYERS}), 0); B += texelFetch(field, q + ivec3(0, 0, ${FIELD_LAYERS * 2}), 0); n += 1.0;
    }
    R /= max(n, 1.0); G /= max(n, 1.0); B /= max(n, 1.0);
  } else {
    for (int i = 0; i < ${RAYS}; i++) {
      float y = 1.0 - (2.0 * float(i) + 1.0) / ${RAYS.toFixed(1)}, f = float(i) * 2.3999632, r = sqrt(1.0 - y * y);
      vec3 d = vec3(r * cos(f), y, r * sin(f)), l = min(seen(a, d), vec3(40.0)); vec4 k = vec4(1.0, d) / ${RAYS.toFixed(1)};
      R += l.r * k; G += l.g * k; B += l.b * k;
    }
  }
  float k = square.z;
  if (k < 0.999) { R = mix(texelFetch(field, mine, 0), R, k); G = mix(texelFetch(field, mine + ivec3(0, 0, ${FIELD_LAYERS}), 0), G, k); B = mix(texelFetch(field, mine + ivec3(0, 0, ${FIELD_LAYERS * 2}), 0), B, k); }
  glFragData[0] = R; glFragData[1] = G; glFragData[2] = B;
}`;

/** Carries a finished square into the block, several slices with one draw; copied one at a time, each of the 18 would be a pass of its own. */
const TAKE = (per: number) => /* glsl */ `
#extension GL_EXT_draw_buffers : require
precision highp float; precision highp int;
layout(location = 0) out vec4 glFragData[${per}];
uniform highp sampler2D red; uniform highp sampler2D green; uniform highp sampler2D blue;
uniform vec3 to;           // corner of the square in the block, first slice of this draw
vec4 slice(int s) {
  ivec2 p = ivec2(gl_FragCoord.xy - to.xy) + ivec2((s % ${FIELD_LAYERS}) * ${SIDE}, 0); int c = s / ${FIELD_LAYERS};
  return c == 0 ? texelFetch(red, p, 0) : c == 1 ? texelFetch(green, p, 0) : c == 2 ? texelFetch(blue, p, 0) : vec4(0.0);
}
void main() {
  int s = int(to.z + 0.5);
${Array.from({ length: per }, (_, i) => `  glFragData[${i}] = slice(s + ${i});`).join("\n")}
}`;

/** Heights of ground and roofs as they come from the horizon's worker: pairs, and the highest of ever larger parts. */
export interface Tops { meta: HeightMeta; levels: Uint16Array<ArrayBuffer>[] }
type Card = Engine & { _gl: WebGL2RenderingContext; _currentFramebuffer: WebGLFramebuffer | null; _bindUnboundFramebuffer(f: WebGLFramebuffer | null): void; _viewport(x: number, y: number, w: number, h: number): void; _bindTextureDirectly(target: number, t: InternalTexture | null, forUse?: boolean, force?: boolean): boolean };

export class SkyField {
  /** the block of points, for the materials; null until all of it has been worked out once */
  texture: BaseTexture | null = null;
  private readonly engine: Card;
  private readonly quad: EffectRenderer;
  private readonly trace: EffectWrapper;
  private readonly shadeFx: EffectWrapper;
  private readonly takeFx: EffectWrapper;
  /** the block's slices as things to draw on, `per` to each */
  private readonly slices: WebGLFramebuffer[] = [];
  private readonly per: number;
  private broken = false;
  private readonly own: BaseTexture;
  private readonly stage: RenderTargetWrapper;
  private readonly shade: RenderTargetWrapper;
  private readonly tops: InternalTexture;
  /** the square of the world each part of the block holds, or NaN */
  private readonly holds = new Float64Array(SQUARES * SQUARES * 2).fill(NaN);
  private turn = 0;
  private strip = 0;
  private strips = 0;
  /** rounds of the whole block since the light changed last */
  private calm = 0;
  private readonly lit = { x: 9, y: 9, z: 9, r: -1 };
  /** milliseconds are up to the card; this counts squares worked out */
  done = 0;

  constructor(private readonly scene: Scene, private readonly env: Env, private readonly sky: Sky, private readonly aerial: BaseTexture, private readonly land: Tops) {
    const engine = (this.engine = scene.getEngine() as Card), gl = engine._gl, C = Constants, { nx, nz } = land.meta;
    this.quad = new EffectRenderer(engine);
    this.trace = new EffectWrapper({ engine, name: "skyField", fragmentShader: TRACE, uniformNames: ["land", "most", "square", "sunDir", "sunE", "rect"], samplerNames: ["tops", "shade", "field", "skyCube", "aerial"] });
    this.shadeFx = new EffectWrapper({ engine, name: "skyShade", fragmentShader: SHADE, uniformNames: ["land", "most", "sunDir"], samplerNames: ["tops"] });
    const field = engine.createRawTexture3D(null, FIELD_N, FIELD_N, FIELD_LAYERS * 3, C.TEXTUREFORMAT_RGBA, false, false, Texture.BILINEAR_SAMPLINGMODE, null, C.TEXTURETYPE_HALF_FLOAT);
    field.isReady = true;
    this.own = new BaseTexture(scene, field);
    this.own.name = "skyField"; this.own.gammaSpace = false;
    this.own.wrapU = this.own.wrapV = Texture.WRAP_ADDRESSMODE; this.own.wrapR = Texture.CLAMP_ADDRESSMODE;
    this.stage = engine.createMultipleRenderTarget({ width: SIDE * FIELD_LAYERS, height: SIDE }, { textureCount: 3, types: [2, 2, 2], samplingModes: [1, 1, 1], formats: [5, 5, 5], generateDepthBuffer: false, generateMipMaps: false }, true);
    const per = (this.per = Math.min(8, (gl.getParameter(gl.MAX_DRAW_BUFFERS) as number | null) || 8));   // null while the card is gone, just before the page starts again
    this.takeFx = new EffectWrapper({ engine, name: "skyTake", fragmentShader: TAKE(per), uniformNames: ["to"], samplerNames: ["red", "green", "blue"] });
    for (let first = 0; first < FIELD_LAYERS * 3; first += per) {
      const f = gl.createFramebuffer()!, on: number[] = [];
      engine._bindUnboundFramebuffer(f);
      for (let i = 0; i < per && first + i < FIELD_LAYERS * 3; i++) { gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, field._hardwareTexture!.underlyingResource as WebGLTexture, 0, first + i); on.push(gl.COLOR_ATTACHMENT0 + i); }
      gl.drawBuffers(on);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) this.broken = true;                    // then the simpler estimate stays
      this.slices.push(f);
    }
    engine._bindUnboundFramebuffer(null);
    this.shade = engine.createRenderTargetTexture({ width: Math.floor((nx * 2) / SHADE_STEP), height: Math.floor((nz * 2) / SHADE_STEP) }, { type: C.TEXTURETYPE_HALF_FLOAT, format: C.TEXTUREFORMAT_RED, samplingMode: Texture.BILINEAR_SAMPLINGMODE, generateDepthBuffer: false, generateMipMaps: false });

    const t = gl.createTexture()!, n = land.levels.length;
    this.tops = engine.wrapWebGLTexture(t, true, Texture.NEAREST_NEAREST_MIPNEAREST, nx, nz);
    engine._bindTextureDirectly(gl.TEXTURE_2D, this.tops, false, true);
    gl.texStorage2D(gl.TEXTURE_2D, n, gl.RG16UI, nx, nz);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    land.levels.forEach((d, i) => gl.texSubImage2D(gl.TEXTURE_2D, i, 0, 0, nx >> i, nz >> i, gl.RG_INTEGER, gl.UNSIGNED_SHORT, d));
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST_MIPMAP_NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    land.levels.length = 0;                                               // it's on the card now
  }

  /** The heights of the whole map, when it began with coarser ones (firstMaps.ts). */
  async renew(levels: Uint16Array<ArrayBuffer>[]): Promise<void> {
    const { nx, nz } = this.land.meta, gl = this.engine._gl;
    for (const [i, d] of levels.entries()) await renew(this.scene, this.tops, i, nx >> i, nz >> i, gl.RG_INTEGER, gl.UNSIGNED_SHORT, 2, d);
    this.calm = 0;                                                        // all of it once more
  }

  private common(e: Effect): void {
    const { x0, z0, scale, base, nx, nz } = this.land.meta;
    e._bindTexture("tops", this.tops);
    e.setFloat4("land", x0, z0, scale, base);
    e.setFloat2("most", nx, nz);
    e.setVector3("sunDir", this.sky.lightDir);
  }

  private pass(fx: EffectWrapper, out: RenderTargetWrapper, bind: (e: Effect) => void): void {
    fx.onApplyObservable.clear();
    fx.onApplyObservable.addOnce(() => { fx.effect.setFloat2("scale", 1, 1); this.common(fx.effect); bind(fx.effect); });
    this.quad.render(fx, out);
  }

  /** Once per frame, before anything that uses the field is drawn. `n` squares are worked out; all of them on the loading screen. */
  update(x: number, z: number, n = 1): void {
    const { trace, shadeFx, engine, sky, holds } = this;
    if (this.broken || !trace.effect.isReady() || !this.takeFx.effect.isReady() || !shadeFx.effect.isReady() || !sky.ready || !this.aerial.isReady()) return;
    const L = sky.lightDir, c = sky.lightColor, was = this.lit, sum = c.r + c.g + c.b;
    if (Math.abs(L.x - was.x) + Math.abs(L.y - was.y) + Math.abs(L.z - was.z) > 0.004 || Math.abs(sum - was.r) > 0.02 * was.r) {
      if (Math.abs(L.x - was.x) + Math.abs(L.y - was.y) + Math.abs(L.z - was.z) > 0.15) this.strips = 0;                 // the clock has been set
      was.x = L.x; was.y = L.y; was.z = L.z; was.r = sum; this.calm = 0;
    }
    // the shadows' heights, a strip a frame; at first all of them
    const w = this.shade.width, h = this.shade.height;
    if (this.calm < 2 || this.strips < STRIPS) for (let i = this.strips < STRIPS ? STRIPS : 1; i > 0; i--) {
      const y = Math.floor((h * this.strip) / STRIPS), y1 = Math.floor((h * (this.strip + 1)) / STRIPS);
      engine.enableScissor(0, y, w, y1 - y);
      this.pass(shadeFx, this.shade, () => {});
      engine.disableScissor();
      this.strip = (this.strip + 1) % STRIPS; this.strips++;
    }
    const ex = Math.floor(x / SQUARE_M + 0.5) - SQUARES / 2, ez = Math.floor(z / SQUARE_M + 0.5) - SQUARES / 2;
    const slot = (sx: number, sz: number) => ((((sz % SQUARES) + SQUARES) % SQUARES) * SQUARES + (((sx % SQUARES) + SQUARES) % SQUARES)) * 2;
    // what has come into reach first, the nearest of it; then around in turns, every second time near the viewer
    for (; n > 0; n--) {
      let bx = NaN, bz = NaN, best = 1e9;
      for (let j = 0; j < SQUARES; j++) for (let i = 0; i < SQUARES; i++) {
        const sx = ex + i, sz = ez + j, s = slot(sx, sz);
        if (holds[s] === sx && holds[s + 1] === sz) continue;
        const d = Math.abs((sx + 0.5) * SQUARE_M - x) + Math.abs((sz + 0.5) * SQUARE_M - z);
        if (d < best) { best = d; bx = sx; bz = sz; }
      }
      const isNew = best < 1e9;
      if (!isNew) {
        if (!this.texture) this.texture = this.own;
        if (this.calm >= 5) return;
        const t = this.turn++;
        if (t % (SQUARES * SQUARES * 2) === 0) this.calm++;
        if (t % 2) { const k = (t >> 1) % 9; bx = Math.floor(x / SQUARE_M) - 1 + (k % 3); bz = Math.floor(z / SQUARE_M) - 1 + Math.floor(k / 3); } else { const k = (t >> 1) % (SQUARES * SQUARES); bx = ex + (k % SQUARES); bz = ez + Math.floor(k / SQUARES); }
      }
      this.square(bx, bz, isNew ? 1 : 0.5);
      const s = slot(bx, bz);
      holds[s] = bx; holds[s + 1] = bz;
      this.done++;
    }
  }

  private square(sx: number, sz: number, share: number): void {
    const { sky, env } = this, c = sky.lightColor, [x0, z0, x1, z1] = env.lampRect;
    this.pass(this.trace, this.stage, (e) => {
      e._bindTexture("shade", this.shade.texture);
      e.setTexture("field", this.own);
      e.setTexture("skyCube", sky.environment);
      e.setTexture("aerial", this.aerial);
      e.setFloat4("square", sx * SIDE, sz * SIDE, share, SKY_CALM * (1 - env.night));
      e.setFloat3("sunE", c.r / Math.PI, c.g / Math.PI, c.b / Math.PI);
      e.setFloat4("rect", x0, z0, 1 / (x1 - x0), 1 / (z1 - z0));
    });
    this.take((((sx % SQUARES) + SQUARES) % SQUARES) * SIDE, (((sz % SQUARES) + SQUARES) % SQUARES) * SIDE);
  }

  private take(x: number, y: number): void {
    const { engine, quad, takeFx: fx, stage } = this, e = fx.effect;
    quad.saveStates();
    this.slices.forEach((f, i) => {
      engine._bindUnboundFramebuffer(f);
      engine._viewport(x, y, SIDE, SIDE);
      if (!i) {
        quad.applyEffectWrapper(fx);
        e.setFloat2("scale", 1, 1);
        e._bindTexture("red", stage.textures![0]); e._bindTexture("green", stage.textures![1]); e._bindTexture("blue", stage.textures![2]);
      }
      e.setFloat3("to", x, y, i * this.per);
      quad.draw();
    });
    engine._bindUnboundFramebuffer(null);
    quad.restoreStates();
  }
}
