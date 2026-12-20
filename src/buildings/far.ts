import type { Scene } from "@babylonjs/core/scene";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { LayerTexture } from "../core/textures";

const W = 1024, H = 640;

/**
 * How far things in the rooms of shops are from the window and how thick they are (`d_{i}.webp`, blender/facades/pack_rooms.py), one layer for each room. The two are bits in red
 * and green (`roomFar`, window.ts), so the pictures must come to the card as they are: not packed, not resized, without smaller copies.
 */
export class FarArray extends LayerTexture {
  constructor(scene: Scene, name: string, private readonly urls: string[]) {
    super(scene, name);
  }
  /** `turn`: one layer at a time, each when this says so. */
  async fill(turn?: () => Promise<void>): Promise<void> {
    const engine = this.getScene()!.getEngine() as unknown as { _gl: WebGL2RenderingContext; wipeCaches(all?: boolean): void }, gl = engine._gl, T = gl.TEXTURE_2D_ARRAY, store = gl.createTexture()!;
    const bind = () => { gl.activeTexture(gl.TEXTURE0); gl.bindTexture(T, store); };
    bind(); gl.texStorage3D(T, 1, gl.RG8, W, H, this.urls.length); engine.wipeCaches(true);
    try {
      for (let i = 0; i < this.urls.length; i++) {
        const r = await fetch(this.urls[i]);
        if (!r.ok) throw new Error(`${this.urls[i]}: ${r.status}`);
        const bmp = await createImageBitmap(await r.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
        if (bmp.width !== W || bmp.height !== H) throw new Error(`${this.urls[i]}: ${bmp.width} by ${bmp.height}`);
        await turn?.();
        bind();
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false); gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
        gl.texSubImage3D(T, 0, 0, 0, i, W, H, 1, gl.RG, gl.UNSIGNED_BYTE, bmp);
        bmp.close(); engine.wipeCaches(true);
      }
    } catch (e) { gl.deleteTexture(store); throw e; }
    const tex = this.getInternalTexture()!, hold = tex._hardwareTexture as unknown as { underlyingResource: WebGLTexture; set(t: WebGLTexture): void };
    gl.deleteTexture(hold.underlyingResource); hold.set(store);
    tex.width = tex.baseWidth = W; tex.height = tex.baseHeight = H; tex.depth = tex.baseDepth = this.urls.length;
    tex._cachedAnisotropicFilteringLevel = tex._cachedWrapU = tex._cachedWrapV = null;
    engine.wipeCaches(true); this.updateSamplingMode(Texture.NEAREST_SAMPLINGMODE);
    this.full = true;
  }
}
