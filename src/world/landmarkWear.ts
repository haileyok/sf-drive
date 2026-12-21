import type { Material } from "@babylonjs/core/Materials/material";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import type { Env } from "../core/env";

class Defines {
  LANDMARK = false;
}

/** One lux on the scale of core/accents.ts. */
const LUX = 0.0031;

/**
 * Dirt and floodlight of a landmark, both baked (blender/landmarks/weather.py) and laid over its walls by a second set of UVs.
 * `dirt`: 204 = clean, less = soot, rain marks, a damp foot, more = washed. `light`: the root of what falls on the wall at night, with the shadows of
 * cornices and columns. Small pieces have both in their corners: colour, and in alpha the root of the light. A second UV below zero is no place in the
 * sheets but the strength of what the corner gives off: the hulls of all buildings share one material.
 */
export class Wear extends MaterialPluginBase {
  dirt: BaseTexture;
  light: BaseTexture;
  private lamp = Color3.Black();

  constructor(m: Material, private readonly env: Env, clean: BaseTexture, white: BaseTexture) {
    super(m, "LandmarkWear", 220, new Defines() as unknown as Record<string, boolean>);
    this.dirt = clean;
    this.light = white;
    this._enable(true);
  }

  /** `lux` where the map is white */
  shine(lux: number, color: string): void { this.lamp = Color3.FromHexString(color).toLinearSpace().scale(lux * LUX); }

  override getClassName() { return "LandmarkWear"; }
  override prepareDefines(d: MaterialDefines): void { (d as unknown as Defines).LANDMARK = true; }
  override isReadyForSubMesh(): boolean { return this.dirt.isReady() && this.light.isReady(); }
  override hasTexture(t: BaseTexture): boolean { return t === this.dirt || t === this.light; }
  override getActiveTextures(a: BaseTexture[]): void { a.push(this.dirt, this.light); }
  override getSamplers(s: string[]): void { s.push("lmDirt", "lmLight"); }
  override getUniforms() { return { ubo: [{ name: "lmLamp", size: 4, type: "vec4" }], fragment: "uniform vec4 lmLamp;" }; }
  override bindForSubMesh(u: UniformBuffer): void {
    const n = this.env.night, c = this.lamp;
    u.updateFloat4("lmLamp", c.r * n, c.g * n, c.b * n, 0);
    u.setTexture("lmDirt", this.dirt);
    u.setTexture("lmLight", this.light);
  }
  override getCustomCode(type: string): Record<string, string> {
    return type === "vertex"
      ? {
          CUSTOM_VERTEX_DEFINITIONS: "varying vec3 vWear; varying float vGlow;",
          CUSTOM_VERTEX_MAIN_END: `vWear = vec3(0.0, 0.0, 1.0);
          vGlow = 1.0;
          #ifdef UV2
          if (uv2.x < 0.0) vGlow = -uv2.x; else vWear.xy = uv2;
          #endif
          #ifdef VERTEXCOLOR
          vWear.z = color.a;
          #endif`,
        }
      : {
          CUSTOM_FRAGMENT_DEFINITIONS: "varying vec3 vWear; varying float vGlow; uniform sampler2D lmDirt; uniform sampler2D lmLight;",
          CUSTOM_FRAGMENT_UPDATE_ALPHA: `surfaceAlbedo *= pow(vec3(texture2D(lmDirt, vWear.xy).r * 1.25), vec3(0.90, 1.0, 1.14)); // soot is brown`,
          CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: `finalEmissive *= vGlow;
          if (lmLamp.x + lmLamp.y + lmLamp.z > 0.0) {
            vec3 lm_root = texture2D(lmLight, vWear.xy).rgb * vWear.z;
            finalDiffuse += baseColor * lm_root * lm_root * lmLamp.rgb;
          }`,
        };
  }
}
