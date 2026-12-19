import { Constants } from "@babylonjs/core/Engines/constants";
import { ShaderMaterial } from "@babylonjs/core/Materials/shaderMaterial";
import type { Scene } from "@babylonjs/core/scene";
import type { Sky } from "../core/sky";

const VERT = /* glsl */ `
precision highp float;
attribute vec3 position; attribute vec2 uv; attribute vec4 color;
uniform mat4 world; uniform mat4 viewProjection; uniform vec3 eye;
varying vec2 vU; varying vec4 vC; varying vec3 vP;
void main() {
  vec3 p = (world * vec4(position, 1.0)).xyz;
  vU = uv; vC = color; vP = p;
  gl_Position = viewProjection * vec4(mix(p, eye, 0.0045), 1.0);
}`;

const FRAG = /* glsl */ `
precision highp float;
uniform sampler2D noiseTex; uniform vec3 eye;
varying vec2 vU; varying vec4 vC; varying vec3 vP;
float N(vec2 p) { return texture2D(noiseTex, p).r; }
float h1(float n) { return fract(sin(n * 91.345) * 47453.5453); }
void main() {
  float park = step(8.0, vU.x), x = vU.x - 16.0 * park, s = vU.y, age = vC.r, stop = vC.g, seed = vC.b * 37.0;
  vec2 p = vP.xz;
  float mid = N(p * 0.17 + 0.3), fine = N(p * 0.9), streak = N(vec2(x * 0.11 + seed, s * 0.006));
  float f = 1.0;
  if (park < 0.5) {
    // tyres polish two tracks, engines drip between them, most of all where cars wait
    float wheel = exp(-pow((abs(x + (streak - 0.5) * 0.3) - 0.79) / 0.27, 2.0)), centre = exp(-pow((x + (streak - 0.5) * 0.35) / 0.40, 2.0));
    f += wheel * mix(0.10, -0.05, age) * (0.5 + streak);
    f -= centre * (0.10 + 0.10 * age + 0.30 * stop) * (0.35 + 1.1 * streak);
    f -= centre * smoothstep(0.60, 0.70, fine * 0.6 + mid * 0.4) * (0.12 + 0.34 * stop);
    f -= wheel * stop * smoothstep(0.35, 0.7, N(vec2(x * 0.5, s * 0.02 + seed))) * 0.16;
  } else {
    // one leaking engine after another
    float c = s / 5.7, i = floor(c), h = h1(i + seed), k = h1(i * 3.1 + seed);
    vec2 d = vec2(x - (h - 0.5) * 0.5, (fract(c) - 0.28 - 0.3 * k) * 5.7);
    float r = mix(0.12, 0.62, h * h) * (0.55 + 0.9 * N(p * 0.8 + 0.1));
    f -= (1.0 - smoothstep(r * 0.35, r, length(d))) * mix(0.15, 0.5, k) * step(0.25, h1(i + seed * 2.0));
    f -= smoothstep(0.66, 0.74, fine * 0.75 + mid * 0.25) * 0.22 * exp(-dot(d, d) * 0.5);
    f -= 0.05 * mid;
  }
  float far = exp(-distance(eye, vP) / 700.0);
  f = mix(1.0, f, vC.a * far);
  // oil is a little brown
  gl_FragColor = vec4(f, mix(f, 1.0, -0.02 * step(f, 0.98)), f - 0.03 * (1.0 - f), 0.0);
}`;

/** Tracks, oil and rubber per lane. Multiplies whatever has been drawn below it, so it needs no light of its own. */
export function createRoadWear(scene: Scene, sky: Sky): ShaderMaterial {
  const m = new ShaderMaterial("road wear", scene, { vertexSource: VERT, fragmentSource: FRAG }, {
    attributes: ["position", "uv", "color"], uniforms: ["world", "viewProjection", "eye"], samplers: ["noiseTex"], needAlphaBlending: true,
  });
  m.alphaMode = Constants.ALPHA_MULTIPLY;
  m.disableDepthWrite = true;
  m.setTexture("noiseTex", sky.noise);
  m.onBindObservable.add(() => {
    const c = scene.activeCamera;
    if (c) m.setVector3("eye", c.globalPosition);
  });
  return m;
}
