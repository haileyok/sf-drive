import { Constants } from "@babylonjs/core/Engines/constants";
import { ShaderMaterial } from "@babylonjs/core/Materials/shaderMaterial";
import { Vector2, Vector4 } from "@babylonjs/core/Maths/math.vector";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";
import type { Sky } from "../core/sky";
import { view as sight } from "../core/view";

// A wire is thinner than a pixel from a few metres away. It is drawn at least one pixel wide and made as faint as the part of the
// pixel it really covers, so that it neither breaks into dashes nor turns into a rope.
const VERT = /* glsl */ `
precision highp float;
attribute vec3 position; attribute vec3 dir; attribute vec2 uv;
uniform mat4 world; uniform mat4 viewProjection; uniform vec3 eye; uniform vec2 px;
varying float vCover; varying vec3 vN; varying float vD; varying float vSide;
void main() {
  vec3 p = (world * vec4(position, 1.0)).xyz, to = eye - p;
  float d = length(to);
  vec3 across = cross(dir, to / d);
  across /= max(length(across), 1e-4);
  float pixel = d * px.x, half_ = max(uv.y, 0.55 * pixel);     // px.x: metres per pixel at one metre
  vCover = min(1.0, uv.y / half_) * exp(-d / px.y);
  vN = normalize(cross(across, dir)); vD = d; vSide = uv.x;
  if (vN.y < 0.0) vN = -vN;
  gl_Position = viewProjection * vec4(p + across * uv.x * half_, 1.0);
}`;
const FRAG = /* glsl */ `
precision highp float;
uniform vec4 light; uniform vec3 sunColor; uniform vec3 ambient;
varying float vCover; varying vec3 vN; varying float vD; varying float vSide;
void main() {
  // black rubber or dull copper, with a line of light on top
  vec3 c = vec3(0.030, 0.028, 0.026) * (ambient + sunColor * max(light.y, 0.0) * 0.32);
  c += sunColor * 0.012 * pow(max(dot(vN, normalize(light.xyz + vec3(0.0, 0.6, 0.0))), 0.0), 24.0) * light.w;
  gl_FragColor = vec4(c, vCover);
}`;

export function createWires(scene: Scene, sky: Sky, env: Env): ShaderMaterial {
  const m = new ShaderMaterial("wires", scene, { vertexSource: VERT, fragmentSource: FRAG }, {
    attributes: ["position", "dir", "uv"], uniforms: ["world", "viewProjection", "eye", "px", "light", "sunColor", "ambient"], needAlphaBlending: true,
  });
  m.alphaMode = Constants.ALPHA_COMBINE;
  m.backFaceCulling = false;
  m.disableDepthWrite = true;
  const px = new Vector2(), light = new Vector4();
  m.onBindObservable.add(() => {
    const c = scene.activeCamera;
    if (!c) return;
    m.setVector3("eye", c.globalPosition);
    m.setVector2("px", px.set((2 * Math.tan(c.fov / 2)) / (scene.getEngine().getRenderHeight(true) * sight.share), 900 / (1 + 6 * env.fog)));
    const L = sky.lightDir;
    m.setVector4("light", light.set(L.x, L.y, L.z, L.y > 0 ? 1 : 0));
    m.setColor3("sunColor", sky.lightColor);
    m.setVector3("ambient", c.globalPosition.clone().setAll(sky.ambientLuminance));
  });
  return m;
}
