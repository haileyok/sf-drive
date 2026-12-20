import { Constants } from "@babylonjs/core/Engines/constants";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import { ShaderMaterial } from "@babylonjs/core/Materials/shaderMaterial";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { Vector3, Vector4 } from "@babylonjs/core/Maths/math.vector";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";
import { HAZE_GLSL, hazeAir } from "../core/haze";
import type { MeshData } from "../core/sfm";
import { toMesh } from "../core/meshes";
import type { Sky } from "../core/sky";
import { byChoice, drawPieces, inPieces, view } from "../core/view";

/**
 * The Bay Bridge (pipeline/ground_bridge.py). Four things to draw: the steel and concrete, their finer parts within FINE metres, the ropes, and
 * the lamps at night. Cables and hangers are thinner than a pixel from most places, so they are ribbons that are never narrower than one, and as
 * faint as the part of it that they really cover (like the wires over the streets, wires.ts). A lamp is a disc in the same way.
 */
const FINE = 900;

const HEAD = /* glsl */ `
precision highp float;
uniform mat4 viewProjection; uniform vec3 eye; uniform float px;       // metres per pixel at one metre
`;
const ROPE_V = /* glsl */ `${HEAD}
attribute vec3 position; attribute vec3 dir; attribute vec2 uv;
varying float vCover; varying float vSide; varying vec3 vAt; varying vec3 vAcross; varying vec3 vDir;
void main() {
  vec3 to = eye - position; float d = length(to);
  vec3 across = cross(dir, to / d); across /= max(length(across), 1e-4);
  float wide = max(uv.y, 0.55 * d * px);
  vCover = min(1.0, uv.y / wide); vSide = uv.x; vAcross = across; vDir = dir;
  vAt = position + across * uv.x * wide;
  gl_Position = viewProjection * vec4(vAt, 1.0);
}`;
const AIR = /* glsl */ `
precision highp float;
uniform vec3 eye; uniform vec4 light; uniform vec4 air; uniform vec3 glow; uniform sampler2D lut;       // light: its direction as x, z, y
${HAZE_GLSL}
`;
const ROPE_F = /* glsl */ `${AIR}
uniform vec3 sunColor; uniform vec3 ambient;
varying float vCover; varying float vSide; varying vec3 vAt; varying vec3 vAcross; varying vec3 vDir;
void main() {
  vec3 front = normalize(cross(vAcross, vDir)); if (dot(front, eye - vAt) < 0.0) front = -front;
  vec3 n = vAcross * vSide + front * sqrt(max(0.0, 1.0 - vSide * vSide));
  vec3 L = vec3(light.x, light.z, light.y);
  vec3 c = vec3(0.335, 0.345, 0.350) * (ambient * (0.75 + 0.25 * n.y) + sunColor * max(dot(n, L), 0.0) * 0.318);
  gl_FragColor = vec4(applyHaze(c, eye, vAt, lut, vec4(normalize(light.xy + vec2(1e-5, 0.0)), 0.0, 0.0), air, glow), vCover);
}`;
const LAMP_V = /* glsl */ `${HEAD}
attribute vec3 position; attribute vec2 uv; attribute vec2 lamp;
varying vec2 vUV; varying vec3 vAt; varying vec3 vLight;
void main() {
  vec3 to = eye - position; float d = length(to);
  vec3 f = to / d, side = normalize(cross(f, vec3(0.0, 1.0, 0.0))), up = cross(side, f);
  float r = max(lamp.x, 0.85 * d * px), part = lamp.x / r;
  vUV = uv * 1.6; vAt = position;
  // bulbs strung along the cables, floodlights over the roadway, red ones for the pilots
  vec4 kind = lamp.y < 0.5 ? vec4(1.0, 0.78, 0.50, 170.0) : lamp.y < 1.5 ? vec4(1.0, 0.86, 0.66, 260.0) : vec4(1.0, 0.06, 0.03, 260.0);
  vLight = kind.rgb * min(kind.w * part * part, 9.0);
  gl_Position = viewProjection * vec4(position + (side * uv.x + up * uv.y) * r * 1.6 + f * 0.6, 1.0);
}`;
const LAMP_F = /* glsl */ `${AIR}
uniform float night;
varying vec2 vUV; varying vec3 vAt; varying vec3 vLight;
void main() {
  float a = exp(-2.2 * dot(vUV, vUV)) - 0.035; if (a < 0.0) discard;
  vec4 l = vec4(normalize(light.xy + vec2(1e-5, 0.0)), 0.0, 0.0);
  vec3 through = applyHaze(vLight, eye, vAt, lut, l, air, glow) - applyHaze(vec3(0.0), eye, vAt, lut, l, air, glow);
  gl_FragColor = vec4(max(through, 0.0) * a * night, 1.0);
}`;

/** Those pieces of a mesh that are near. */
function upClose(table: Float32Array) {
  const n = table.length / 8, start = new Int32Array(n), count = new Int32Array(n);
  let k = 0, sum = 0;
  return {
    eye: Vector3.Zero(),
    pick(): boolean {
      k = sum = 0;
      if (view.pass !== "picture") return false;
      const { x, z } = this.eye;
      for (let i = 0, o = 0; i < n; i++, o += 8) {
        const dx = Math.max(0, table[o + 2] - x, x - table[o + 5]), dz = Math.max(0, table[o + 4] - z, z - table[o + 7]);
        if (dx * dx + dz * dz > FINE * FINE || !view.sees(table[o + 2], table[o + 3], table[o + 4], table[o + 5], table[o + 6], table[o + 7])) continue;
        start[k] = table[o]; count[k++] = table[o + 1]; sum += table[o + 1] / 3;
      }
      return k > 0;
    },
    draw: (e: AbstractEngine) => drawPieces(e, start, count, k),
    get drawn() { return sum; },
  };
}

export function makeBridge(scene: Scene, env: Env, sky: Sky, parts: MeshData[]): void {
  const paint = new PBRMaterial("bridge", scene), px = () => (2 * Math.tan(scene.activeCamera!.fov / 2)) / (scene.getEngine().getRenderHeight(true) * view.share);
  paint.metallic = 0; paint.roughness = 0.62; paint.specularIntensity = 0.6;
  const thin = (name: string, vertexSource: string, fragmentSource: string, attributes: string[], alpha: number) => {
    const m = new ShaderMaterial(name, scene, { vertexSource, fragmentSource }, {
      attributes, uniforms: ["viewProjection", "eye", "px", "light", "air", "glow", "sunColor", "ambient", "night"], samplers: ["lut"], needAlphaBlending: true,
    });
    m.alphaMode = alpha; m.backFaceCulling = false; m.disableDepthWrite = true;
    const light = new Vector4(), air = new Vector4(), dim = new Vector3();
    m.onBindObservable.add(() => {
      const c = scene.activeCamera, L = sky.lightDir, a = hazeAir(env);
      if (!c) return;
      m.setVector3("eye", c.globalPosition); m.setFloat("px", px()); m.setFloat("night", env.night);
      m.setVector4("light", light.set(L.x, L.z, L.y, 0)); m.setVector4("air", air.set(a[0], a[1], a[2], 0));
      m.setColor3("glow", sky.glow); m.setTexture("lut", sky.lut);
      m.setColor3("sunColor", sky.lightColor); m.setVector3("ambient", dim.setAll(sky.ambientLuminance));
    });
    return m;
  };
  const rope = thin("bridge ropes", ROPE_V, ROPE_F, ["position", "dir", "uv"], Constants.ALPHA_COMBINE), lamp = thin("bridge lamps", LAMP_V, LAMP_F, ["position", "uv", "lamp"], Constants.ALPHA_ADD);
  for (const d of parts) {
    const m = toMesh(`bridge ${d.name}`, d, scene);
    m.material = d.material === "bridge_rope" ? rope : d.material === "bridge_lamp" ? lamp : paint;
    m.freezeWorldMatrix();
    m.receiveShadows = false;
    if (d.material === "bridge_fine" && d.pieces) {
      const c = upClose(d.pieces);
      scene.onBeforeRenderObservable.add(() => { if (scene.activeCamera) c.eye.copyFrom(scene.activeCamera.globalPosition); });
      byChoice(m, c);
    } else if (m.material === paint) inPieces(m, d.pieces);
    if (m.material === lamp) scene.onBeforeRenderObservable.add(() => { const on = env.night > 0.02; if (m.isEnabled() !== on) m.setEnabled(on); });
  }
}
