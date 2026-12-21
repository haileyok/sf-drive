/**
 * NVIDIA's driver for Linux keeps a copy of everything that is uploaded until the graphics card has fetched it, and it may only have a gigabyte for that. While
 * a place loads, hundreds of megabytes come at once, so after every `every` bytes the page waits until the card has caught up.
 */
export function paceUploads(gl: WebGL2RenderingContext, every = 96e6): void {
  const info = gl.getExtension("WEBGL_debug_renderer_info"), card = String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
  if (!/nvidia/i.test(card) || !/linux/i.test(navigator.userAgent)) return; // only that driver has the limit, and waiting costs frames
  let bytes = 0;
  const add = (n: number) => { if ((bytes += n) > every) { bytes = 0; gl.finish(); } };
  const size = (d: unknown) => (typeof d === "number" ? 0 : (d as ArrayBufferView | null)?.byteLength ?? 0);
  const wrap = (name: "bufferData" | "bufferSubData" | "texImage2D" | "texSubImage2D" | "texSubImage3D" | "texImage3D", bytesOf: (a: unknown[]) => number) => {
    const f = gl[name] as (...a: unknown[]) => void;
    (gl as unknown as Record<string, unknown>)[name] = (...a: unknown[]) => { f.apply(gl, a); add(bytesOf(a)); };
  };
  const area = (o: unknown) => { const s = o as { width?: number; height?: number } | null; return s && typeof s === "object" && s.width ? s.width * (s.height ?? 1) * 4 : 0; };
  wrap("bufferData", (a) => size(a[1]));
  wrap("bufferSubData", (a) => size(a[2]));
  for (const t of ["texImage2D", "texSubImage2D", "texSubImage3D", "texImage3D"] as const) wrap(t, (a) => {
    if (t === "texSubImage2D" && a.length === 9) return (a[4] as number) * (a[5] as number) * 4; // a strip of a picture (net.ts)
    const d = a[a.length - 1]; return size(d) || (ArrayBuffer.isView(a[a.length - 2]) ? size(a[a.length - 2]) : area(d)); });
}

/**
 * A `flat varying` takes its value from the last corner of a triangle, says WebGL. On a Mac's card it can only be the first, so there the browser turns the corners of every single run
 * of triangles round before it draws it, with a job of its own for the card each time (ANGLE keeps no more than four of them). All our flat values are the same at all three corners,
 * so which one it is doesn't matter, and nothing has to be turned. &lastvertex: as WebGL has it, to compare.
 */
export function flatFromFirst(gl: WebGL2RenderingContext): void {
  const e = gl.getExtension("WEBGL_provoking_vertex") as { FIRST_VERTEX_CONVENTION_WEBGL: number; provokingVertexWEBGL(mode: number): void } | null;
  if (e && !/[?&]lastvertex\b/.test(location.search)) e.provokingVertexWEBGL(e.FIRST_VERTEX_CONVENTION_WEBGL);
}
