import "@babylonjs/core/Engines/Extensions/engine.rawTexture";
import "@babylonjs/core/Engines/Extensions/engine.renderTargetCube";
import "@babylonjs/core/Materials/Textures/baseTexture.polynomial";
import "@babylonjs/core/Shaders/hdrFiltering.fragment";
import "@babylonjs/core/Shaders/hdrFiltering.vertex";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { RenderTargetWrapper } from "@babylonjs/core/Engines/renderTargetWrapper";
import { Constants } from "@babylonjs/core/Engines/constants";
import { EffectRenderer, EffectWrapper } from "@babylonjs/core/Materials/effectRenderer";
import { Effect } from "@babylonjs/core/Materials/effect";
import { ShaderMaterial } from "@babylonjs/core/Materials/shaderMaterial";
import { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import { ProceduralTexture } from "@babylonjs/core/Materials/Textures/Procedurals/proceduralTexture";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import { SphericalHarmonics, SphericalPolynomial } from "@babylonjs/core/Maths/sphericalPolynomial";
import { Vector3, Vector4 } from "@babylonjs/core/Maths/math.vector";
import { CreateBox } from "@babylonjs/core/Meshes/Builders/boxBuilder";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import tables from "./atmosphere.bin?url";
import { ATMO_GLSL, AtmosphereModel, MH, MW, RB, TH, TW } from "./atmosphere";
import type { Env } from "./env";

/** Sun irradiance above the atmosphere, in scene units. Everything else is relative to it. */
export const SUN_E = 10;
/** Far brighter than the real moon, so that a moonlit park is readable next to street lights. */
const MOON_E = 0.012;

/** Shared by the dome, the reflection cube and the haze: clear-sky lookup by direction. */
export const SKY_LOOKUP_GLSL = /* glsl */ `
vec3 skyLookup(sampler2D lut, vec3 d, vec2 lightAz) {
  float v = sqrt(asin(clamp(d.y, 0.0, 1.0)) / 1.5707963);
  float c = dot(normalize(d.xz + vec2(1e-5, 0.0)), lightAz);
  float u = acos(clamp(c, -1.0, 1.0)) / 3.14159265;
  return texture2D(lut, vec2(u * (255.0 / 256.0) + 0.5 / 256.0, v * (127.0 / 128.0) + 0.5 / 128.0)).rgb;
}`;

const SKY_GLSL = /* glsl */ `
uniform sampler2D skyLut; uniform sampler2D noiseTex;
uniform vec3 lightDir; uniform vec3 sunDir; uniform vec3 moonDir; uniform vec3 lightCol; uniform vec3 lightTop;
uniform vec4 cloud;      // coverage of the low deck, cirrus amount, time, night
uniform vec3 glow;       // light of the city on the lower sky
uniform vec3 nightSky;   // airglow and scattered starlight
uniform float withDisc;
${SKY_LOOKUP_GLSL}
float hash13(vec3 p) { p = fract(p * 0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }

vec3 stars(vec3 d) {
  vec3 q = d * 210.0, c = floor(q);
  float h = hash13(c);
  if (h < 0.9935) return vec3(0.0);
  vec3 o = vec3(hash13(c + 7.1), hash13(c + 3.7), hash13(c + 9.3)) * 0.3 + 0.35;                        // whole within its cell, or it's cut to a sickle
  float m = smoothstep(0.32, 0.0, length(q - c - o));
  float mag = pow(hash13(c + 1.3), 9.0) * 1.0 + 0.035;
  return mix(vec3(1.0, 0.82, 0.62), vec3(0.72, 0.84, 1.0), hash13(c + 5.5)) * m * mag * 0.03;
}

// Two decks: thin high cirrus, and broken stratocumulus under it, lit by the active light.
vec4 clouds(vec3 d, vec3 clear) {
  if (d.y < 0.015) return vec4(0.0);
  float t = cloud.z, mu = dot(d, lightDir);
  float hg = 0.55 + 0.9 * pow(max(mu, 0.0), 6.0) + 2.5 * pow(max(mu, 0.0), 60.0);
  vec4 acc = vec4(0.0);
  {
    vec2 p = d.xz / (d.y + 0.12) * 1.35 + vec2(t * 0.004, t * 0.0012);
    vec2 w = texture2D(noiseTex, p * 0.045).rg - 0.5;
    float a = texture2D(noiseTex, vec2(p.x * 0.05, p.y * 0.16) + w * 0.22).r;
    float b = texture2D(noiseTex, vec2(p.x * 0.17, p.y * 0.62) + w * 0.5).g;
    float dens = smoothstep(0.46, 0.95, a * 0.72 + b * 0.34) * cloud.y;
    float fade = smoothstep(0.02, 0.22, d.y);
    vec3 c = lightTop * 0.055 * hg + clear * 0.55;
    acc = vec4(c, dens * 0.55 * fade);
  }
  if (cloud.x > 0.01) {
    vec2 p = d.xz / (d.y + 0.05) * 0.62 + vec2(t * 0.012, t * 0.005);
    float n = texture2D(noiseTex, p * 0.11).r * 0.62 + texture2D(noiseTex, p * 0.37 + 0.3).g * 0.28 + texture2D(noiseTex, p * 1.3).b * 0.14;
    float dens = smoothstep(1.02 - cloud.x * 0.62, 1.2 - cloud.x * 0.42, n + 0.18);
    // density a step towards the light tells how much is in shade
    vec2 q = p + normalize(lightDir.xz + 1e-4) * 0.16 * (1.0 - 0.6 * abs(lightDir.y));
    float n2 = texture2D(noiseTex, q * 0.11).r * 0.62 + texture2D(noiseTex, q * 0.37 + 0.3).g * 0.28 + texture2D(noiseTex, q * 1.3).b * 0.14;
    float lit = exp(-3.2 * max(0.0, n2 + 0.18 - (1.02 - cloud.x * 0.62)) * (0.6 + dens));
    vec3 c = lightCol * (0.10 * lit * hg + 0.015) + clear * (0.55 + 0.25 * lit) + glow * 0.35;
    float fade = smoothstep(0.015, 0.16, d.y);
    float al = dens * fade * 0.96;
    acc = vec4(mix(acc.rgb * acc.a, c, al), acc.a + al - acc.a * al);
    acc.rgb /= max(acc.a, 1e-4);
    acc.rgb = mix(acc.rgb, c, al);
  }
  return acc;
}

vec3 skyColor(vec3 d) {
  vec3 dd = vec3(d.x, max(d.y, 0.0), d.z);
  vec3 L = skyLookup(skyLut, normalize(dd + vec3(0.0, 1e-4, 0.0)), normalize(lightDir.xz + 1e-6));
  float low = exp(-max(d.y, 0.0) * 5.0);
  vec3 base = L + nightSky + glow * (0.16 + low);
  vec4 c = clouds(normalize(dd + vec3(0.0, 1e-4, 0.0)), base);
  vec3 bg = base;
  if (withDisc > 0.5) {
    float night = cloud.w;
    if (night > 0.01) bg += stars(d) * night * smoothstep(0.0, 0.25, d.y);
    float s = dot(d, sunDir);
    // limb-darkened disc, a little larger than life
    float disc = smoothstep(0.9999845, 0.9999895, s);
    bg += lightCol * disc * 260.0 * step(-0.05, sunDir.y) * step(0.5, dot(lightDir, sunDir));
    float m = dot(d, moonDir);
    if (m > 0.99985) {
      vec3 up = abs(moonDir.y) > 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
      vec3 mx = normalize(cross(up, moonDir)), my = cross(moonDir, mx);
      vec2 q = vec2(dot(d, mx), dot(d, my)) / 0.0085;
      float r2 = dot(q, q);
      if (r2 < 1.0) {
        vec3 n = normalize(vec3(q, sqrt(1.0 - r2)));
        float maria = texture2D(noiseTex, q * 0.16 + 0.21).r;
        float sh = clamp(dot(n, normalize(vec3(0.35, 0.2, 0.85))) * 1.4, 0.0, 1.0);
        bg += vec3(1.0, 0.95, 0.86) * 0.32 * sh * (0.55 + 0.6 * maria) * smoothstep(1.0, 0.93, r2) * smoothstep(0.0, 0.5, night + 0.1);
      }
    }
  }
  return mix(bg, c.rgb, c.a);
}`;

const NOISE_FRAG = /* glsl */ `
precision highp float; varying vec2 vUV;
vec2 h22(vec2 p, float per) { p = mod(p, per); vec3 q = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973)); q += dot(q, q.yzx + 33.33); return fract((q.xx + q.yz) * q.zy); }
float grad(vec2 p, float per) {
  vec2 i = floor(p), f = fract(p), u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  float a = dot(h22(i, per) * 2.0 - 1.0, f), b = dot(h22(i + vec2(1, 0), per) * 2.0 - 1.0, f - vec2(1, 0));
  float c = dot(h22(i + vec2(0, 1), per) * 2.0 - 1.0, f - vec2(0, 1)), d = dot(h22(i + 1.0, per) * 2.0 - 1.0, f - 1.0);
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
float worley(vec2 p, float per) {
  vec2 i = floor(p), f = fract(p); float m = 1.0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { vec2 o = vec2(float(x), float(y)); vec2 r = o + h22(i + o, per) - f; m = min(m, dot(r, r)); }
  return 1.0 - sqrt(m);
}
void main() {
  float a = 0.0, w = 0.0, amp = 0.5, g = 0.0;
  for (int o = 0; o < 6; o++) { float per = 4.0 * pow(2.0, float(o)); a += amp * grad(vUV * per + float(o) * 17.0, per); g += amp * worley(vUV * per * 1.0, per); w += amp; amp *= 0.5; }
  float fine = grad(vUV * 64.0, 64.0) * 0.6 + grad(vUV * 128.0, 128.0) * 0.4;
  gl_FragColor = vec4(clamp(a / w * 1.1 + 0.5, 0.0, 1.0), g / w, fine * 0.7 + 0.5, 1.0);
}`;

const LUT_FRAG = /* glsl */ `
precision highp float; varying vec2 vUV; uniform vec3 lightDir; uniform float mieK; uniform float lightE;
${ATMO_GLSL}
void main() {
  vec2 q = clamp((vUV * vec2(256.0, 128.0) - 0.5) / vec2(255.0, 127.0), 0.0, 1.0);
  float el = q.y * q.y * 1.5707963, az = q.x * 3.14159265;
  vec2 l = normalize(lightDir.xz + 1e-6), s = vec2(-l.y, l.x);
  vec2 h = l * cos(az) + s * sin(az);
  gl_FragColor = vec4(skyScatter(vec3(h.x * cos(el), sin(el), h.y * cos(el)), lightDir, mieK) * lightE, 1.0);
}`;

/** As far as anything can be: so it may be drawn after all the rest, and is worked out only where nothing stands before it (drawOrder.ts). `half`: depth runs from 0 to 1 and backwards. */
const domeVert = (half: boolean) => /* glsl */ `
precision highp float; attribute vec3 position; uniform mat4 world; uniform mat4 viewProjection; varying vec3 vDir;
void main() { vDir = position; gl_Position = viewProjection * world * vec4(position, 1.0); gl_Position.z = ${half ? "0.0" : "gl_Position.w"}; }`;
/** In the mirror for the cars (withDisc = 0) the street ends some way off, and under it stood the glow of the evening sky: a bright strip along the sill of every car. */
const DOME_FRAG = /* glsl */ `precision highp float; varying vec3 vDir; ${SKY_GLSL}
uniform vec3 groundCol;
void main() {
  vec3 d = normalize(vDir), c = skyColor(d);
  if (withDisc < 0.5) c = mix(groundCol, c, smoothstep(-0.05, 0.01, d.y));
  gl_FragColor = vec4(c, 1.0);
}`;
/** Lower half of the reflection cube: a dim street rather than a void. */
const CUBE_FRAG = /* glsl */ `precision highp float; varying vec3 direction; ${SKY_GLSL}
uniform vec3 groundCol;
void main() {
  vec3 d = normalize(direction);
  vec3 c = min(skyColor(d), vec3(60.0));
  gl_FragColor = vec4(mix(groundCol, c, smoothstep(-0.05, 0.03, d.y)), 1.0);
}`;

const SAMPLERS = ["skyLut", "noiseTex"];
const UNIFORMS = ["lightDir", "sunDir", "moonDir", "lightCol", "lightTop", "cloud", "glow", "nightSky", "withDisc", "groundCol"];
const CUBE = 128;
// Same face frames as Babylon's HDRFiltering, so the cube is oriented like any other environment texture.
const FACES = [
  [new Vector3(0, 0, -1), new Vector3(0, -1, 0), new Vector3(1, 0, 0)],
  [new Vector3(0, 0, 1), new Vector3(0, -1, 0), new Vector3(-1, 0, 0)],
  [new Vector3(1, 0, 0), new Vector3(0, 0, 1), new Vector3(0, 1, 0)],
  [new Vector3(1, 0, 0), new Vector3(0, 0, -1), new Vector3(0, -1, 0)],
  [new Vector3(1, 0, 0), new Vector3(0, -1, 0), new Vector3(0, 0, 1)],
  [new Vector3(-1, 0, 0), new Vector3(0, -1, 0), new Vector3(0, 0, -1)],
];

export class Sky {
  readonly dome: Mesh;
  readonly lut: ProceduralTexture;
  readonly noise: ProceduralTexture;
  /** Prefiltered reflection cube with ambient light; assign to scene.environmentTexture. */
  readonly environment: BaseTexture;
  /** The body that currently lights the city: sun by day, moon at night. */
  readonly lightDir = new Vector3(0, 1, 0);
  readonly lightColor = new Color3();
  /** Mean sky and ground light, used for exposure. */
  ambientLuminance = 1;
  readonly glow = new Color3();
  private readonly night = new Color3();
  clouds = 0.32;
  cirrus = 0.75;

  private readonly model: AtmosphereModel;
  private readonly mat: ShaderMaterial;
  private readonly engine: AbstractEngine;
  private readonly quad: EffectRenderer;
  private readonly cubeFx: EffectWrapper;
  private readonly filterFx: EffectWrapper;
  private readonly source: RenderTargetWrapper;
  private readonly filtered: [RenderTargetWrapper, RenderTargetWrapper];
  private readonly sourceTex: BaseTexture;
  private readonly lightTop = new Color3();
  private readonly ground = new Color3();
  private front = 0;
  private step = 0;
  private time = 0;
  private primed = false;
  private lastDir = new Vector3(9, 9, 9);
  private readonly cloudVec = new Vector4();

  /** The sky's tables as they lie on the server; null if they don't come, then it works them out itself. */
  static tables = async (): Promise<Float32Array | null> => {
    try { const r = await fetch(tables); return r.ok ? new Float32Array(await r.arrayBuffer()) : null; } catch { return null; }
  };

  constructor(scene: Scene, private readonly env: Env, ready: Float32Array | null = null) {
    this.model = new AtmosphereModel(1, ready);
    const engine = (this.engine = scene.getEngine());
    const table = (d: Float32Array, w: number, h: number) => {
      const t = RawTexture.CreateRGBATexture(d, w, h, scene, false, false, Texture.BILINEAR_SAMPLINGMODE, Constants.TEXTURETYPE_FLOAT);
      t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
      return t;
    };
    const trans = table(this.model.transmittance, TW, TH), multi = table(this.model.multi, MW, MH);

    Effect.ShadersStore["sfNoisePixelShader"] = NOISE_FRAG;
    this.noise = new ProceduralTexture("skyNoise", 1024, "sfNoise", scene, null, true);
    this.noise.refreshRate = 0;
    this.noise.wrapU = this.noise.wrapV = Texture.WRAP_ADDRESSMODE;

    Effect.ShadersStore["sfSkyLutPixelShader"] = LUT_FRAG;
    this.lut = new ProceduralTexture("skyLut", { width: 256, height: 128 }, "sfSkyLut", scene, null, false, false, Constants.TEXTURETYPE_HALF_FLOAT);
    this.lut.wrapU = this.lut.wrapV = Texture.CLAMP_ADDRESSMODE;
    this.lut.setTexture("transLut", trans).setTexture("multiLut", multi).setFloat("mieK", 1);
    this.lut.refreshRate = 1;
    this.lut.onGeneratedObservable.add(() => void this.wait--);

    Effect.ShadersStore["sfDomeVertexShader"] = domeVert(engine.useReverseDepthBuffer);
    Effect.ShadersStore["sfDomeFragmentShader"] = DOME_FRAG;
    const mat = (this.mat = new ShaderMaterial("sky", scene, "sfDome", {
      attributes: ["position"], uniforms: ["world", "viewProjection", ...UNIFORMS], samplers: SAMPLERS,
    }));
    mat.backFaceCulling = false;
    mat.disableDepthWrite = true;
    mat.setTexture("skyLut", this.lut).setTexture("noiseTex", this.noise);
    this.dome = CreateBox("sky", { size: 50000 }, scene);
    this.dome.material = mat;
    this.dome.infiniteDistance = true;
    this.dome.isPickable = false;
    this.dome.alwaysSelectAsActiveMesh = true;
    this.dome.receiveShadows = false;

    this.quad = new EffectRenderer(engine);
    const fx = (name: string, fragment: string, uniforms: string[], samplers: string[], defines: string[] = []) =>
      new EffectWrapper({ engine, name, vertexShader: "hdrFiltering", fragmentShader: fragment, useShaderStore: true, uniformNames: ["up", "right", "front", ...uniforms], samplerNames: samplers, defines });
    Effect.ShadersStore["sfCubeFragmentShader"] = CUBE_FRAG;
    this.cubeFx = fx("sfCube", "sfCube", UNIFORMS, SAMPLERS);
    this.filterFx = fx("sfFilter", "hdrFiltering", ["vFilteringInfo", "hdrScale", "alphaG"], ["inputTexture"], ["#define NUM_SAMPLES 64u"]);
    const cube = () => {
      const rt = engine.createRenderTargetCubeTexture(CUBE, {
        format: Constants.TEXTUREFORMAT_RGBA, type: Constants.TEXTURETYPE_HALF_FLOAT, createMipMaps: true, generateMipMaps: false,
        generateDepthBuffer: false, generateStencilBuffer: false, samplingMode: Constants.TEXTURE_BILINEAR_SAMPLINGMODE,
      });
      engine.updateTextureWrappingMode(rt.texture!, 0, 0, 0);
      engine.updateTextureSamplingMode(Constants.TEXTURE_TRILINEAR_SAMPLINGMODE, rt.texture!, true);
      return rt;
    };
    this.source = cube();
    this.filtered = [cube(), cube()];
    this.sourceTex = new BaseTexture(scene, this.source.texture);
    this.sourceTex.gammaSpace = false;
    const envTex = (this.environment = new BaseTexture(scene, this.filtered[0].texture));
    envTex.name = "skyEnvironment";
    envTex.gammaSpace = false;
    envTex.lodGenerationScale = 0.8;
    envTex.coordinatesMode = Texture.CUBIC_MODE;
    for (const f of this.filtered) {
      f.texture!.isReady = true;
      // The two take turns. Left unset, the second one counted as gamma: wrong reflections, and all shaders built once more.
      (f.texture as unknown as { _gammaSpace: boolean })._gammaSpace = false;
    }
    this.updateLight();
  }

  get ready(): boolean {
    return this.primed;
  }

  /** After a jump in time: draw the light of the sky anew, once its table (a frame behind) has caught up. */
  refresh(): void {
    this.primed = false;
    this.step = 0;
    this.wait = 2;
  }
  /**
   * How often the sky's table still has to be drawn first: with the clock standing still the cube is drawn only once. Counted by the table itself,
   * since nothing at all is drawn behind the loading screen; counting frames gave a night with the reflections of the afternoon.
   */
  private wait = 2;

  /** Call once per frame before rendering. */
  update(dt: number): void {
    this.time += dt;
    this.updateLight();
    if (!this.cubeFx.effect.isReady() || !this.filterFx.effect.isReady() || !this.lut.isReady() || !this.noise.isReady()) return;
    // Somebody set the clock, or the moon took over from the sun: the table is still that of before, and with the clock standing still nobody would look again.
    if (this.primed && Vector3.Dot(this.lastDir, this.lightDir) < 0.9995) this.refresh();
    // A full refresh takes seven frames: one to draw the sky into the cube, six to filter it.
    const moved = Vector3.Dot(this.lastDir, this.lightDir) < 0.99998 || this.step > 0;
    if (!this.primed && this.wait <= 0) {
      this.lastDir.copyFrom(this.lightDir);
      this.drawSource();
      for (let f = 0; f < 6; f++) this.filterFace(f);
      this.swap();
      this.primed = true;
    } else if (this.primed && moved) {
      if (this.step === 0) {
        this.lastDir.copyFrom(this.lightDir);
        this.drawSource();
      } else this.filterFace(this.step - 1);
      this.step = (this.step + 1) % 7;
      if (this.step === 0) this.swap();
    }
  }

  /** what the light from the sky was last worked out for: direction, night, fog, clouds */
  private readonly known = [9, 9, 9, 9, 9, 9];
  private updateLight(): void {
    const { env } = this;
    // Street lights here are about a hundred times too bright next to the sun, or a day and a night wouldn't fit in one
    // exposure range. Twilight gets the same boost, or the lamps would swallow the blue hour.
    const useMoon = env.sunDir.y < -0.17;
    const dir = useMoon ? env.moonDir : env.sunDir;
    this.lightDir.copyFrom(dir);
    const down = Math.min(1, Math.max(0, -env.sunDir.y / 0.11));
    const E = useMoon ? MOON_E * Math.min(1, Math.max(0, (-0.17 - env.sunDir.y) / 0.08)) * Math.min(1, Math.max(0, dir.y * 6)) : SUN_E * (1 + 34 * down * down);
    const t: [number, number, number] = [0, 0, 0];
    this.model.sunTransmittance(RB + 0.05, dir.y, t);
    this.lightColor.set(t[0] * E, t[1] * E, t[2] * E);
    this.model.sunTransmittance(RB + 9, dir.y, t);
    this.lightTop.set(t[0] * E, t[1] * E, t[2] * E);
    // Skyglow of a city of LEDs and old sodium lamps on a slightly hazy night.
    const g = env.night * (0.0016 + 0.012 * env.fog * env.fog);
    this.glow.set(g * 1.0, g * 0.8, g * 0.66);
    this.night.set(env.night * 0.00035, env.night * 0.0006, env.night * 0.0013);
    this.lut.setVector3("lightDir", dir);
    this.lut.setFloat("lightE", E);

    const m = this.mat;
    m.setVector3("lightDir", dir).setVector3("sunDir", env.sunDir).setVector3("moonDir", env.moonDir);
    m.setColor3("lightCol", this.lightColor).setColor3("lightTop", this.lightTop).setColor3("glow", this.glow).setColor3("nightSky", this.night).setColor3("groundCol", this.ground);
    m.setVector4("cloud", this.cloudVec.set(this.clouds, this.cirrus, this.time, env.night));
    m.setFloat("withDisc", 1);
    // the sun creeps: its light on the shady sides is worked out again when it has moved by a tenth of its width
    const k = this.known, n = env.night, dx = dir.x - k[0], dy = dir.y - k[1], dz = dir.z - k[2], way = dx * dx + dy * dy + dz * dz, off = Math.max(Math.abs(n - k[3]), Math.abs(env.fog - k[4]), Math.abs(this.clouds - k[5]));
    const jump = !this.primed || way > 1e-4 || off > 0.05;
    if (!jump) {
      if (this.gather) { if (this.gather.next().done) this.gather = null; return; }
      if (way < 8e-7 && off < 0.004) return;
    }
    k[0] = dir.x; k[1] = dir.y; k[2] = dir.z; k[3] = n; k[4] = env.fog; k[5] = this.clouds;
    this.gather = this.harmonics(E, dir.clone());
    if (jump) { while (!this.gather.next().done); this.gather = null; }
  }
  /** the light from the sky while it is being worked out, a quarter with each picture: all of it at once took two milliseconds of one picture and none of the next */
  private gather: Generator<void, void> | null = null;

  private drawSource(): void {
    const e = this.engine, fx = this.cubeFx;
    this.quad.saveStates();
    this.quad.setViewport();
    this.quad.applyEffectWrapper(fx);
    for (let f = 0; f < 6; f++) {
      e.bindFramebuffer(this.source, f, undefined, undefined, true, 0);
      this.quad.applyEffectWrapper(fx);
      const x = fx.effect;
      this.setFace(x, f);
      x.setVector3("lightDir", this.lightDir).setVector3("sunDir", this.env.sunDir).setVector3("moonDir", this.env.moonDir);
      x.setColor3("lightCol", this.lightColor).setColor3("lightTop", this.lightTop).setColor3("glow", this.glow).setColor3("nightSky", this.night).setColor3("groundCol", this.ground);
      x.setFloat4("cloud", this.clouds, this.cirrus, this.time, this.env.night).setFloat("withDisc", 0);
      x.setTexture("skyLut", this.lut);
      x.setTexture("noiseTex", this.noise);
      this.quad.draw();
    }
    this.quad.restoreStates();
    e.restoreDefaultFramebuffer();
    e.updateTextureSamplingMode(Constants.TEXTURE_TRILINEAR_SAMPLINGMODE, this.source.texture!, true); // makes the mips
  }

  private filterFace(f: number): void {
    const e = this.engine, fx = this.filterFx, out = this.filtered[1 - this.front];
    const levels = Math.log2(CUBE) + 1;
    this.quad.saveStates();
    this.quad.setViewport();
    for (let lod = 0; lod < levels; lod++) {
      e.bindFramebuffer(out, f, undefined, undefined, true, lod);
      this.quad.applyEffectWrapper(fx);
      const x = fx.effect;
      this.setFace(x, f);
      x.setFloat("hdrScale", 1).setFloat2("vFilteringInfo", CUBE, levels);
      x.setTexture("inputTexture", this.sourceTex);
      x.setFloat("alphaG", lod === 0 ? 0 : Math.pow(2, lod / 0.8) / CUBE);
      this.quad.draw();
    }
    this.quad.restoreStates();
    e.restoreDefaultFramebuffer();
  }

  private setFace(x: Effect, f: number): void {
    x.setVector3("up", FACES[f][0]).setVector3("right", FACES[f][1]).setVector3("front", FACES[f][2]);
  }

  private swap(): void {
    this.front = 1 - this.front;
    const t = this.filtered[this.front].texture!;
    t._sphericalPolynomial = this.poly;
    this.environment._texture = t;
  }

  private poly = new SphericalPolynomial();

  /** Ambient light: projects the clear sky, clouds as a mild whitening, and the lit ground onto harmonics. */
  private *harmonics(E: number, L: Vector3): Generator<void, void> {
    const sh = new SphericalHarmonics();
    const c: [number, number, number] = [0, 0, 0];
    const col = new Color3(), dir = new Vector3();
    const N = 48;
    let skyR = 0, skyG = 0, skyB = 0;
    const up: [Vector3, Color3][] = [];
    for (let i = 0; i < N; i++) {
      if (i && i % 16 === 0) yield;
      const y = 1 - (i + 0.5) / N, r = Math.sqrt(1 - y * y), a = i * 2.399963;
      this.model.radiance(r * Math.cos(a), y, r * Math.sin(a), L.x, L.y, L.z, c, 10);
      const low = 0.16 + Math.exp(-y * 5);
      const cl = this.clouds * 0.45;
      const lum = (c[0] + c[1] + c[2]) / 3;
      const k = new Color3(
        (c[0] * (1 - cl) + lum * 1.25 * cl) * E + this.night.r + this.glow.r * low,
        (c[1] * (1 - cl) + lum * 1.25 * cl) * E + this.night.g + this.glow.g * low,
        (c[2] * (1 - cl) + lum * 1.25 * cl) * E + this.night.b + this.glow.b * low,
      );
      up.push([new Vector3(r * Math.cos(a), y, r * Math.sin(a)), k]);
      skyR += (k.r * y * 2) / N; skyG += (k.g * y * 2) / N; skyB += (k.b * y * 2) / N;
    }
    yield;
    // Radiance of the street and facades below: asphalt and stucco lit by sun and sky.
    const s = Math.max(0, L.y) / Math.PI;
    const n = this.env.night;
    this.ground.set(
      0.17 * (this.lightColor.r * s + skyR) + 0.004 * n,
      0.16 * (this.lightColor.g * s + skyG) + 0.0029 * n,
      0.15 * (this.lightColor.b * s + skyB) + 0.002 * n,
    );
    // Light from one surface to the next: about half of what a spot sees is in the sun. Pavement reflects 0.2 of it, painted wood and
    // stucco 0.45, and those catch it when it's low (2/pi: the mean over all directions that face the sun).
    const across = Math.sqrt(Math.max(0, 1 - L.y * L.y)) * Math.min(1, Math.max(0, L.y * 12));
    const lit = (0.5 * (0.2 * Math.max(0, L.y) + 0.45 * 0.64 * across)) / Math.PI;
    this.env.bounce.set(this.lightColor.r * lit + 0.155 * skyR, 0.94 * this.lightColor.g * lit + 0.145 * skyG, 0.84 * this.lightColor.b * lit + 0.13 * skyB);
    const w = (2 * Math.PI) / N;
    for (const [d, k] of up) {
      sh.addLight(d, k, w);
      dir.set(d.x, -d.y, d.z);
      col.copyFrom(this.ground);
      sh.addLight(dir, col, w);
    }
    sh.convertIncidentRadianceToIrradiance();
    sh.convertIrradianceToLambertianRadiance();
    this.poly = SphericalPolynomial.FromHarmonics(sh);
    const t = this.environment?._texture;
    if (t) t._sphericalPolynomial = this.poly;
    this.ambientLuminance = 0.25 * skyR + 0.6 * skyG + 0.15 * skyB;
  }
}
