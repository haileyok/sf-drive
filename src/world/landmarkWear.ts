import type { Material } from "@babylonjs/core/Materials/material";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import type { Env } from "../core/env";
import type { Sky } from "../core/sky";
import { MIRROR_BASE_GLSL, MIRROR_GLSL, MIRROR_SAMPLERS, MIRROR_UNIFORMS, bindMirror } from "../buildings/mirror";

class Defines {
  LANDMARK = false;
  /** glass with rooms behind it that mirrors the city (buildings/mirror.ts) */
  LM_MIRROR = false;
}

/** One lux on the scale of core/accents.ts. */
const LUX = 0.0031;
/**
 * What lights a room behind the glass by day, in lux, on the day's scale (a hundred times below the night's, accents.ts): an office or a lobby
 * has 300 to 500, the plaza before it 20,000 and more. So the panes show the sky and the street, and the room only dimly, best where they lie in shade.
 */
const DAY_ROOM = (500 * LUX) / 100;
/** The part of the lamps that burns by day (`day`) is lit at two thirds of the night's power: at the full power a lobby under the Hyatt's arcade read as bright as the shaded paving before it. */
const DAY_LAMPS = 2 / 3;

/**
 * Rooms of `size` metres (width, height, depth) seen with their depth. `layers`: the first picture of up to four rooms, of the houses (blender/facades/rooms.py) or, with a file
 * `halls`, of the halls in it (blender/landmarks/halls.py); `power`: how bright they are lit; `day`: the part of it that burns by day, too.
 */
export interface Rooms { size: [number, number, number]; layers: number[]; power: number; halls?: string; day?: number }

/**
 * Dirt and floodlight of a landmark, both baked (blender/landmarks/weather.py) and laid over its walls by a second set of UVs.
 * `dirt`: 204 = clean, less = soot, rain marks, a damp foot, more = washed. `light`: the root of what falls on the wall at night, with the shadows of
 * cornices and columns. Small pieces have both in their corners: colour, and in alpha the root of the light. A second UV below zero is no place in the
 * sheets but the strength of what the corner gives off: the hulls of all buildings share one material.
 */
export class Wear extends MaterialPluginBase {
  /** this material is glass with rooms behind it */
  room: Rooms | null = null;
  dirt: BaseTexture;
  light: BaseTexture;
  private lamp = Color3.Black();
  private one = 0;

  constructor(m: Material, private readonly env: Env, clean: BaseTexture, white: BaseTexture, private readonly rooms: BaseTexture, private readonly sky: Sky | null = null) {
    super(m, "LandmarkWear", 220, new Defines() as unknown as Record<string, boolean>);
    this.dirt = clean;
    this.light = white;
    this._enable(true);
  }

  /** `lux` where the map is white; `one`: all its light has the hue `color`, and the map only says how bright it is (blender/landmarks/lighthue.py) */
  shine(lux: number, color: string, one = false): void {
    this.lamp = Color3.FromHexString(color).toLinearSpace().scale(lux * LUX);
    this.one = one ? 1 : 0;
  }

  override getClassName() { return "LandmarkWear"; }
  override prepareDefines(d: MaterialDefines): void {
    (d as unknown as Defines).LANDMARK = true;
    (d as unknown as Defines).LM_MIRROR = !!(this.room && this.sky);
  }
  override isReadyForSubMesh(): boolean {
    return this.dirt.isReady() && this.light.isReady() && (!this.room || (this.rooms.isReady() && (!this.sky || this.sky.noise.isReady())));
  }
  override hasTexture(t: BaseTexture): boolean { return t === this.dirt || t === this.light; }
  override getActiveTextures(a: BaseTexture[]): void { a.push(this.dirt, this.light); }
  override getSamplers(s: string[]): void { s.push("lmDirt", "lmLight", "lmRooms", ...MIRROR_SAMPLERS); }
  override getUniforms() { return {
    ubo: [...["lmLamp", "lmRoom", "lmPick", "lmDay"].map((name) => ({ name, size: 4, type: "vec4" })), ...MIRROR_UNIFORMS.ubo],
    fragment: `uniform vec4 lmLamp; uniform vec4 lmRoom; uniform vec4 lmPick; uniform vec4 lmDay; ${MIRROR_UNIFORMS.fragment}`,
  }; }
  override bindForSubMesh(u: UniformBuffer): void {
    const n = this.env.night, c = this.lamp;
    u.updateFloat4("lmLamp", c.r * n, c.g * n, c.b * n, this.one);
    const r = this.room, p = r?.layers;
    u.updateFloat4("lmRoom", r?.size[0] ?? 0, r?.size[1] ?? 1, r?.size[2] ?? 1, r ? r.power * (n + (1 - n) * (r.day ?? 0.06) * DAY_LAMPS) : 0);
    u.updateFloat4("lmPick", p?.[0] ?? 0, p?.[1] ?? 0, p?.[2] ?? 0, p?.[3] ?? 0);
    u.updateFloat4("lmDay", n, (1 - n) * DAY_ROOM, 0, 0);
    u.setTexture("lmRooms", this.rooms);
    u.setTexture("lmDirt", this.dirt);
    u.setTexture("lmLight", this.light);
    if (this.room && this.sky) bindMirror(u, this.env, this.sky);
  }
  override getCustomCode(type: string): Record<string, string> {
    return type === "vertex"
      ? {
          CUSTOM_VERTEX_DEFINITIONS: "varying vec3 vWear; varying float vGlow; varying vec2 vRoom;",
          CUSTOM_VERTEX_MAIN_END: `vWear = vec3(0.0, 0.0, 1.0);
          vGlow = 1.0;
          vRoom = vec2(0.0);
          #ifdef UV1
          vRoom = uv;
          #endif
          #ifdef UV2
          if (uv2.x < 0.0) vGlow = -uv2.x; else vWear.xy = uv2;
          #endif
          #ifdef VERTEXCOLOR
          vWear.z = color.a;
          #endif`,
        }
      : {
          CUSTOM_FRAGMENT_DEFINITIONS: `varying vec3 vWear; varying float vGlow; varying vec2 vRoom; uniform sampler2D lmDirt; uniform sampler2D lmLight; uniform highp sampler2DArray lmRooms;
          vec3 lm_room(vec3 at, float lod) { vec3 c = textureLod(lmRooms, at, lod).rgb; return c * (c * (c * 0.305306011 + 0.682171111) + 0.012522878); }
          #if defined(LM_MIRROR) && defined(HAZE_LAMPS)
          // the city's light comes with the haze (core/haze.ts), whose code stands after this: only named here
          vec2 cityUv(vec2 p);
          vec3 lampLight(vec3 P, vec3 N);
          ${MIRROR_BASE_GLSL}
          ${MIRROR_GLSL}
          #endif`,
          CUSTOM_FRAGMENT_UPDATE_ALPHA: `surfaceAlbedo *= pow(vec3(texture2D(lmDirt, vWear.xy).r * 1.25), vec3(0.90, 1.0, 1.14)); // soot is brown
          vec3 lm_in = vec3(0.0);
          if (lmRoom.w > 0.0) {
            // the whole part of u (classic.py, Hall): picture, whether the light is on, turned round, its colour; then where the pane stands before its room, and where the
            // eye's ray meets floor, wall or ceiling. A point at the depth z lies in the picture where someone sees it who stands as far before the window as the room is deep.
            float code = floor(vRoom.x), turned = mod(floor(code * 0.125), 2.0) * 2.0 - 1.0, hue = floor(code * 0.0625) / 3.0;
            vec3 lm_n = normalize(vNormalW), lm_t = normalize(vec3(-lm_n.z, 0.0, lm_n.x)), lm_v = normalize(vEyePosition.xyz - vPositionW);
            if (dFdx(vRoom.x) * dot(dFdx(vPositionW), lm_t) + dFdy(vRoom.x) * dot(dFdy(vPositionW), lm_t) < 0.0) lm_t = -lm_t; // the other half of a building that is its own mirror image
            vec2 s = vec2(-dot(lm_v, lm_t), -lm_v.y) / max(dot(lm_v, lm_n), 0.06), p = vec2((vRoom.x - code - 0.5) * lmRoom.x, (1.0 - vRoom.y) * lmRoom.y); // in the files v runs downwards
            vec2 wall = vec2((s.x > 0.0 ? 0.5 : -0.5) * lmRoom.x, s.y > 0.0 ? lmRoom.y : 0.0) - p, way = abs(wall) / max(abs(s), vec2(1e-3));
            float z = clamp(min(way.x, way.y), 0.0, lmRoom.z);
            vec2 hit = p + s * z, at = clamp(vec2(hit.x / lmRoom.x * turned, hit.y / lmRoom.y - 0.5) / (1.0 + z / lmRoom.z) + 0.5, 0.004, 0.996), px = fwidth(vPositionW.xz);
            float lod = log2(max(max(length(px), fwidth(vPositionW.y)) / lmRoom.x * float(textureSize(lmRooms, 0).x), 1.0)), pic = lmPick[int(mod(code, 4.0))];
            // by day the room has its own light (DAY_ROOM) and the glass gives back only what it mirrors; at night, as before, the street's light falls on the room's picture
            vec3 lm_day = lm_room(vec3(at, pic), lod);
            surfaceAlbedo = lm_day * 0.4 * lmDay.x;
            lm_in = lm_room(vec3(at, pic + 1.0), lod) * mod(floor(code * 0.25), 2.0) * mix(vec3(1.0, 0.78, 0.53), vec3(0.94, 0.97, 1.0), hue) * lmRoom.w + lm_day * lmDay.y;
            #ifndef REFLECTION
            // without a sky to mirror: the room less what the glass would mirror (Schlick from the 11 % of two panes, landmarks.ts)
            float lm_f = 0.11 + 0.89 * pow(1.0 - clamp(dot(lm_v, lm_n), 0.0, 1.0), 5.0);
            surfaceAlbedo *= 1.0 - lm_f; lm_in *= 1.0 - lm_f;
            #endif
          }`,
          CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: `
          #ifdef REFLECTION
          #if defined(LM_MIRROR) && defined(HAZE_LAMPS)
          // by day the glass mirrors the houses across the street, the trees, the parked cars and the street; the sky beyond is the cube's
          vec4 lm_cy = mirrorCity(vPositionW, normalize(vNormalW), reflect(-viewDirectionW, normalW), reflectionOut.environmentIrradiance, distance(vEyePosition.xyz, vPositionW));
          finalRadianceScaled = finalRadianceScaled * lm_cy.a + lm_cy.rgb * colorSpecularEnvironmentReflectance;
          #endif
          // what the glass mirrors is that much less of the room, as with the houses' panes (buildings/material.ts)
          lm_in *= 1.0 - clamp(colorSpecularEnvironmentReflectance.g, 0.0, 0.95);
          #endif
          finalEmissive = finalEmissive * vGlow + lm_in;
          if (lmLamp.x + lmLamp.y + lmLamp.z > 0.0) {
            vec3 lm_root = texture2D(lmLight, vWear.xy).rgb;
            // a small picture packed twice keeps no hue in the dark, it makes red and green blotches there: below two or three lux only its brightness counts, and all over where the light has one hue
            float lm_grey = dot(lm_root, vec3(0.30, 0.59, 0.11));
            lm_root = lmLamp.w > 0.5 ? vec3(lm_grey) : mix(lm_grey * vec3(1.04, 1.0, 0.93), lm_root, smoothstep(0.04, 0.16, lm_grey));
            lm_root *= vWear.z;
            finalDiffuse += baseColor * lm_root * lm_root * lmLamp.rgb;
          }`,
        };
  }
}
