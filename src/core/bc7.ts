/**
 * Packs pictures into BC7 blocks on the graphics card itself, while a place loads: a quarter of the memory of plain pixels, and less to fetch for every
 * pixel drawn, without a byte more to download. Each block of 4 x 4 is tried as one line through all four channels (mode 6) and as a line
 * through three plus one channel by itself (mode 5, four ways); the closest wins.
 */
const VERT = `#version 300 es
void main() { gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0); }`;

const FRAG = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
uniform sampler2D colour; uniform sampler2D other; uniform ivec3 at; uniform int row; uniform bool two;
layout(location = 0) out uvec4 block;
const float W16[16] = float[16](0.0, 4.0, 9.0, 13.0, 17.0, 21.0, 26.0, 30.0, 34.0, 38.0, 43.0, 47.0, 51.0, 55.0, 60.0, 64.0);
const float W4[4] = float[4](0.0, 21.0, 43.0, 64.0);
vec4 B[16]; int I[16]; vec4 E0, E1;                       // what is packed, and what came of it

void bits(inout uvec4 o, uint v, int pos, int n) {
  int w = pos >> 5, s = pos & 31;
  o[w] |= v << uint(s);
  if (s + n > 32) o[w + 1] |= v >> uint(32 - s);
}
vec4 seven(vec4 v) { vec4 k = clamp(floor(v * (127.0 / 255.0) + 0.5), 0.0, 127.0); return k * 2.0 + floor(k / 64.0); }
// seven bits and one that all channels share
vec4 shared7(vec4 v) {
  vec4 a = clamp(floor(v * 0.5 + 0.5), 0.0, 127.0) * 2.0, b = clamp(floor((v - 1.0) * 0.5 + 0.5), 0.0, 127.0) * 2.0 + 1.0, da = a - v, db = b - v;
  return dot(da, da) <= dot(db, db) ? a : b;
}
/** One line through the sixteen, with 4 or 16 steps. Ends in E0 and E1 (0 .. 255), steps in I; returns the squared error. */
float line(bool fine) {
  vec4 mean = vec4(0.0); for (int i = 0; i < 16; i++) mean += B[i]; mean /= 16.0;
  mat4 C = mat4(0.0); for (int i = 0; i < 16; i++) { vec4 d = B[i] - mean; C += outerProduct(d, d); }
  vec4 g = vec4(C[0][0], C[1][1], C[2][2], C[3][3]); float most = max(max(g.x, g.y), max(g.z, g.w));
  vec4 v = (g.x == most ? C[0] : g.y == most ? C[1] : g.z == most ? C[2] : C[3]) + 1e-4;
  for (int k = 0; k < 6; k++) { v = C * v; v /= max(length(v), 1e-9); }
  float lo = 1e9, hi = -1e9; for (int i = 0; i < 16; i++) { float t = dot(B[i] - mean, v); lo = min(lo, t); hi = max(hi, t); }
  vec4 e0 = mean + v * lo, e1 = mean + v * hi; float best = 1e18, steps = fine ? 15.0 : 3.0;
  int J[16];
  for (int k = 0; k < 3; k++) {
    vec4 a = clamp(e0, 0.0, 255.0), b = clamp(e1, 0.0, 255.0);
    if (fine) { a = shared7(a); b = shared7(b); } else { a = seven(a); b = seven(b); }
    vec4 d = b - a; float L = max(dot(d, d), 1e-6), err = 0.0, aa = 0.0, bb = 0.0, ab = 0.0; vec4 x = vec4(0.0), y = vec4(0.0);
    for (int i = 0; i < 16; i++) {
      J[i] = int(clamp(dot(B[i] - a, d) / L, 0.0, 1.0) * steps + 0.5);
      float w = (fine ? W16[J[i]] : W4[J[i]]) / 64.0; vec4 r = floor(a + d * w + 0.5) - B[i];
      err += dot(r, r); aa += (1.0 - w) * (1.0 - w); bb += w * w; ab += w * (1.0 - w); x += (1.0 - w) * B[i]; y += w * B[i];
    }
    if (err < best) { best = err; E0 = a; E1 = b; for (int i = 0; i < 16; i++) I[i] = J[i]; }
    float det = aa * bb - ab * ab;
    if (det < 1e-6) break;
    e0 = (bb * x - ab * y) / det; e1 = (aa * y - ab * x) / det;                 // the ends that fit these steps best
  }
  return best;
}
void main() {
  ivec2 b = (ivec2(gl_FragCoord.xy) + ivec2(0, row)) * 4, last = at.yz - 1; vec4 P[16];
  for (int i = 0; i < 16; i++) {
    ivec2 q = min(b + ivec2(i & 3, i >> 2), last);
    vec4 c = texelFetch(colour, q, at.x); if (two) c.a = texelFetch(other, q, at.x).r;
    P[i] = floor(c * 255.0 + 0.5); B[i] = P[i];
  }
  float best = line(true);
  uvec4 o = uvec4(0u);
  if (I[0] > 7) { vec4 t = E0; E0 = E1; E1 = t; for (int i = 0; i < 16; i++) I[i] = 15 - I[i]; }     // the first one's highest bit isn't stored
  uvec4 u0 = uvec4(E0), u1 = uvec4(E1);
  bits(o, 64u, 0, 7);
  for (int c = 0; c < 4; c++) { bits(o, u0[c] >> 1u, 7 + c * 14, 7); bits(o, u1[c] >> 1u, 14 + c * 14, 7); }
  bits(o, u0.x & 1u, 63, 1); bits(o, u1.x & 1u, 64, 1);
  bits(o, uint(I[0]), 65, 3);
  for (int i = 1; i < 16; i++) bits(o, uint(I[i]), 64 + i * 4, 4);
  block = o;
  for (int turn = 0; turn < 4; turn++) {
    if (best < 8.0) break;                                                         // as good as it gets
    // the channel by itself goes to the fourth place
    float S[16], lo = 255.0, hi = 0.0;
    for (int i = 0; i < 16; i++) {
      vec4 p = P[i]; if (turn == 1) p = p.agbr; else if (turn == 2) p = p.rabg; else if (turn == 3) p = p.rgab;
      S[i] = p.a; lo = min(lo, p.a); hi = max(hi, p.a); B[i] = vec4(p.rgb, 0.0);
    }
    float err = line(false), one = 1e18; int K[16], M[16]; float s0 = lo, s1 = hi, a0 = lo, a1 = hi;
    for (int k = 0; k < 3; k++) {
      float p0 = floor(clamp(s0, 0.0, 255.0) + 0.5), p1 = floor(clamp(s1, 0.0, 255.0) + 0.5), d = p1 - p0, e = 0.0, aa = 0.0, bb = 0.0, ab = 0.0, x = 0.0, y = 0.0;
      for (int i = 0; i < 16; i++) {
        M[i] = abs(d) < 0.5 ? 0 : int(clamp((S[i] - p0) / d, 0.0, 1.0) * 3.0 + 0.5);
        float w = W4[M[i]] / 64.0, r = floor(p0 + d * w + 0.5) - S[i];
        e += r * r; aa += (1.0 - w) * (1.0 - w); bb += w * w; ab += w * (1.0 - w); x += (1.0 - w) * S[i]; y += w * S[i];
      }
      if (e < one) { one = e; a0 = p0; a1 = p1; for (int i = 0; i < 16; i++) K[i] = M[i]; }
      float det = aa * bb - ab * ab; if (det < 1e-6) break;
      s0 = (bb * x - ab * y) / det; s1 = (aa * y - ab * x) / det;
    }
    if (err + one >= best) continue;
    best = err + one;
    if (I[0] > 1) { vec4 t = E0; E0 = E1; E1 = t; for (int i = 0; i < 16; i++) I[i] = 3 - I[i]; }
    if (K[0] > 1) { float t = a0; a0 = a1; a1 = t; for (int i = 0; i < 16; i++) K[i] = 3 - K[i]; }
    o = uvec4(0u); u0 = uvec4(E0); u1 = uvec4(E1);
    bits(o, 32u, 0, 6); bits(o, uint(turn), 6, 2);
    for (int c = 0; c < 3; c++) { bits(o, u0[c] >> 1u, 8 + c * 14, 7); bits(o, u1[c] >> 1u, 15 + c * 14, 7); }
    bits(o, uint(a0), 50, 8); bits(o, uint(a1), 58, 8);
    bits(o, uint(I[0]), 66, 1); bits(o, uint(K[0]), 97, 1);
    for (int i = 1; i < 16; i++) { bits(o, uint(I[i]), 65 + i * 2, 2); bits(o, uint(K[i]), 96 + i * 2, 2); }
    block = o;
  }
}`;

const SHOW = `#version 300 es
precision highp float; precision highp sampler2DArray;
uniform sampler2DArray packed_; layout(location = 0) out vec4 o;
void main() { o = texelFetch(packed_, ivec3(gl_FragCoord.xy, 1), 0); }`;

type Pixels = ImageBitmap | { data: Uint8Array };

export class Packer {
  /** what `texStorage3D` wants */
  readonly format: number;
  private readonly pack: WebGLProgram;
  private readonly at: WebGLUniformLocation | null;
  private readonly two: WebGLUniformLocation | null;
  /** which row of blocks is drawn first */
  private readonly row: WebGLUniformLocation | null;
  private readonly vao: WebGLVertexArrayObject;
  private readonly fbo: WebGLFramebuffer;
  private readonly buf: WebGLBuffer;
  private room_ = 0;
  /** where the pictures wait and the blocks are drawn, one set for every size */
  private readonly sets = new Map<number, { from: [WebGLTexture, WebGLTexture]; to: WebGLTexture }>();

  private constructor(private readonly gl: WebGL2RenderingContext, format: number) {
    this.format = format;
    this.pack = this.program(FRAG);
    this.at = gl.getUniformLocation(this.pack, "at");
    this.two = gl.getUniformLocation(this.pack, "two");
    this.row = gl.getUniformLocation(this.pack, "row");
    gl.useProgram(this.pack);
    gl.uniform1i(gl.getUniformLocation(this.pack, "colour"), 0);
    gl.uniform1i(gl.getUniformLocation(this.pack, "other"), 1);
    this.vao = gl.createVertexArray()!;
    this.fbo = gl.createFramebuffer()!;
    this.buf = gl.createBuffer()!;
  }

  private static made: Packer | null | undefined;
  /** Null when this card can't, or when what it packs doesn't look like what went in. */
  static get(gl: WebGL2RenderingContext): Packer | null {
    if (Packer.made !== undefined) return Packer.made;
    const ext = gl.getExtension("EXT_texture_compression_bptc");
    Packer.made = null;
    if (!ext) return null;
    try {
      const p = new Packer(gl, ext.COMPRESSED_RGBA_BPTC_UNORM_EXT), off = p.test();
      if (off < 6) Packer.made = p; else console.warn(`BC7: off by ${off.toFixed(1)}, textures stay unpacked`);
    } catch (e) { console.warn("BC7:", e); }
    return Packer.made;
  }

  private program(fragment: string): WebGLProgram {
    const gl = this.gl, p = gl.createProgram()!;
    for (const [type, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, fragment]] as const) {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(p, s); gl.deleteShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(String(gl.getShaderInfoLog(s)));
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(String(gl.getProgramInfoLog(p)));
    return p;
  }

  /** Room for `layers` square pictures with all their smaller copies. Bound to TEXTURE_2D_ARRAY afterwards. */
  room(size: number, layers: number): WebGLTexture {
    const gl = this.gl, t = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, t);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, Math.log2(size) + 1, this.format, size, size, layers);
    return t;
  }

  private set(size: number): { from: [WebGLTexture, WebGLTexture]; to: WebGLTexture } {
    const have = this.sets.get(size);
    if (have) return have;
    const gl = this.gl;
    const make = (format: number, s: number, levels: number) => {
      const t = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texStorage2D(gl.TEXTURE_2D, levels, format, s, s);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, levels > 1 ? gl.NEAREST_MIPMAP_NEAREST : gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      return t;
    };
    const levels = Math.log2(size) + 1, b = Math.max(1, size >> 2);
    gl.activeTexture(gl.TEXTURE0);
    const made = { from: [make(gl.RGBA8, size, levels), make(gl.RGBA8, size, levels)] as [WebGLTexture, WebGLTexture], to: make(gl.RGBA32UI, b, 1) };
    this.sets.set(size, made);
    if (b * b * 16 > this.room_) {
      this.room_ = b * b * 16;
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.buf);
      gl.bufferData(gl.PIXEL_PACK_BUFFER, this.room_, gl.STREAM_COPY);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    }
    return made;
  }

  private users = 0;
  /** Between the two calls something is being packed; afterwards the pictures in between are given back. */
  begin(): void { this.users++; }
  end(): void { if (--this.users <= 0) { this.users = 0; this.free(); } }
  private free(): void {
    for (const { from, to } of this.sets.values()) for (const t of [...from, to]) this.gl.deleteTexture(t);
    this.sets.clear();
    if (this.room_ > 16) {
      this.room_ = 16;
      this.gl.bindBuffer(this.gl.PIXEL_PACK_BUFFER, this.buf);
      this.gl.bufferData(this.gl.PIXEL_PACK_BUFFER, 16, this.gl.STREAM_COPY);
      this.gl.bindBuffer(this.gl.PIXEL_PACK_BUFFER, null);
    }
  }

  /** Packs a picture and its smaller copies into one layer. The red of `alpha` becomes the fourth channel. Leaves GL's state in disorder: the caller tells Babylon. */
  put(target: WebGLTexture, size: number, layer: number, colour: Pixels, alpha: Pixels | null): void {
    this.piece(target, layer, 0, 0, size, 0, 0, Math.log2(size), colour, alpha);
  }

  /** The pictures go to where they wait, with their smaller copies. */
  private load(size: number, colour: Pixels, alpha: Pixels | null): { from: [WebGLTexture, WebGLTexture]; to: WebGLTexture } {
    const gl = this.gl, set = this.set(size);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
    [colour, alpha].forEach((p, k) => {
      gl.activeTexture(gl.TEXTURE0 + k);
      gl.bindTexture(gl.TEXTURE_2D, set.from[k]);
      gl.bindSampler(k, null);
      if (!p) return;
      if ("data" in p) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, size, size, gl.RGBA, gl.UNSIGNED_BYTE, p.data);
      else gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, size, size, gl.RGBA, gl.UNSIGNED_BYTE, p);
      gl.generateMipmap(gl.TEXTURE_2D);
    });
    return set;
  }

  /** Everything as `level` needs it. */
  private draw(to: WebGLTexture, two: boolean): void {
    const gl = this.gl;
    for (const s of [gl.DEPTH_TEST, gl.BLEND, gl.CULL_FACE, gl.SCISSOR_TEST, gl.STENCIL_TEST, gl.POLYGON_OFFSET_FILL]) gl.disable(s);
    gl.colorMask(true, true, true, true);
    gl.bindVertexArray(this.vao);
    gl.useProgram(this.pack);
    gl.uniform1i(this.two, two ? 1 : 0);
    gl.uniform1i(this.row, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, to, 0);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    gl.readBuffer(gl.COLOR_ATTACHMENT0);
  }

  /** The copy number `l` of the pictures that wait, packed and put at x, y of level `at`. */
  private level(size: number, l: number, target: WebGLTexture, at: number, x: number, y: number, layer: number): void {
    const gl = this.gl, s = size >> l, b = Math.max(1, s >> 2);
    gl.viewport(0, 0, b, b);
    gl.uniform3i(this.at, l, s, s);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.buf);
    gl.readPixels(0, 0, b, b, gl.RGBA_INTEGER, gl.UNSIGNED_INT, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, this.buf);
    gl.compressedTexSubImage3D(gl.TEXTURE_2D_ARRAY, at, x, y, layer, s, s, 1, this.format, b * b * 16, 0);
    gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
  }

  private rest(was: WebGLFramebuffer | null): void {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, was);
  }

  /**
   * Packs a square part of a picture into its place in one layer, and its smaller copies into those of the levels `from` .. `to` (of the layer): a megabyte at a time, so that
   * the large pictures can come while somebody plays. `x`, `y`: its corner on level 0; its side times 2^`up` is what it covers there. Leaves GL's state in disorder, like `put`.
   */
  piece(target: WebGLTexture, layer: number, x: number, y: number, side: number, up: number, from: number, to: number, colour: Pixels, alpha: Pixels | null): void {
    const gl = this.gl, was = gl.getParameter(gl.FRAMEBUFFER_BINDING) as WebGLFramebuffer | null, set = this.load(side, colour, alpha);
    this.draw(set.to, alpha !== null);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, target);
    for (let l = from; l <= to; l++) this.level(side, l - up, target, l, x >> l, y >> l, layer);
    this.rest(was);
  }

  /**
   * A picture that is on the card already, with its smaller copies, as a packed one; sides that four divides. A map of the whole city keeps the card busy for longer than a
   * frame may take, so each step does a quarter of a million pixels. The caller deletes the old one and says how the new one is read (asking the card how the old one was
   * would wait for everything it has yet to do). Every step leaves GL's state in disorder, like `put`.
   */
  *flat(from: WebGLTexture, w: number, h: number): Generator<void, WebGLTexture> {
    const gl = this.gl, T = gl.TEXTURE_2D, STEP = 2 ** 14, bw = w >> 2, bh = h >> 2, rows = Math.min(bh, Math.max(1, Math.floor(STEP / bw))), levels = Math.floor(Math.log2(Math.max(w, h))) + 1;
    const out = gl.createTexture()!, to = gl.createTexture()!, buf = gl.createBuffer()!;
    let whole = false, had = 0;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(T, out);
    gl.texStorage2D(T, levels, this.format, w, h);
    gl.bindTexture(T, to);
    gl.texStorage2D(T, 1, gl.RGBA32UI, bw, rows);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, buf);
    gl.bufferData(gl.PIXEL_PACK_BUFFER, bw * bh * 16, gl.STREAM_COPY);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    try {
      for (let l = 0; l < levels; l++) {
        const sw = Math.max(1, w >> l), sh = Math.max(1, h >> l), x = (sw + 3) >> 2, y = (sh + 3) >> 2;
        for (let r = 0; r < y; r += rows) {
          if ((had += x * Math.min(rows, y - r)) > STEP) { had = 0; yield; }
          const n = Math.min(rows, y - r), was = gl.getParameter(gl.FRAMEBUFFER_BINDING) as WebGLFramebuffer | null;
          this.draw(to, false);
          gl.uniform1i(this.row, r);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindSampler(0, null);
          gl.bindTexture(T, from);
          gl.viewport(0, 0, x, n);
          gl.uniform3i(this.at, l, sw, sh);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, buf);
          gl.readPixels(0, 0, x, n, gl.RGBA_INTEGER, gl.UNSIGNED_INT, r * x * 16);
          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
          if (r + n === y) {                                              // all of it at once: the browser first blackens what gets only a part
            gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, buf);
            gl.bindTexture(T, out);
            gl.compressedTexSubImage2D(T, l, 0, 0, sw, sh, this.format, x * y * 16, 0);
            gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
          }
          gl.bindTexture(T, null);
          gl.bindVertexArray(null);
          gl.bindFramebuffer(gl.FRAMEBUFFER, was);
        }
      }
      whole = true;
      return out;
    } finally {
      gl.deleteTexture(to); gl.deleteBuffer(buf);
      if (!whole) gl.deleteTexture(out);
    }
  }

  /** Packs a small picture into the second of two layers and looks at what the card makes of it: the mean difference, 0 .. 255. */
  private test(): number {
    const gl = this.gl, n = 32, data = new Uint8Array(n * n * 4);
    for (let y = 0, i = 0; y < n; y++) for (let x = 0; x < n; x++, i += 4) { data[i] = 30 + x * 6; data[i + 1] = 200 - y * 5; data[i + 2] = 90 + ((x + y) & 4) * 6; data[i + 3] = 40 + x * 3 + y * 2; }
    while (gl.getError() !== gl.NO_ERROR) { /* not ours */ }
    const t = this.room(n, 2);
    this.put(t, n, 1, { data }, null);
    const show = this.program(SHOW), out = gl.createTexture()!, got = new Uint8Array(n * n * 4), was = gl.getParameter(gl.FRAMEBUFFER_BINDING) as WebGLFramebuffer | null;
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, out);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, n, n);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, t);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, out, 0);
    gl.viewport(0, 0, n, n);
    gl.bindVertexArray(this.vao);
    gl.useProgram(show);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.readPixels(0, 0, n, n, gl.RGBA, gl.UNSIGNED_BYTE, got);
    const wrong = gl.getError();
    gl.bindVertexArray(null);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, was);
    gl.deleteTexture(t); gl.deleteTexture(out); gl.deleteProgram(show);
    this.free();
    if (wrong) throw new Error(`GL error ${wrong}`);
    let sum = 0;
    for (let i = 0; i < data.length; i++) sum += Math.abs(data[i] - got[i]);
    return sum / data.length;
  }
}
