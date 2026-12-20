/**
 * The driver keeps a copy of everything that is uploaded until the graphics card has fetched it, and it may only have a gigabyte for that. While
 * a place loads, hundreds of megabytes come at once, so after every `every` bytes the page waits until the card has caught up.
 */
export function paceUploads(gl: WebGL2RenderingContext, every = 96e6): void {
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
  for (const t of ["texImage2D", "texSubImage2D", "texSubImage3D", "texImage3D"] as const) wrap(t, (a) => { const d = a[a.length - 1]; return size(d) || (ArrayBuffer.isView(a[a.length - 2]) ? size(a[a.length - 2]) : area(d)); });
}
