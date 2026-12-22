/** Files that may lie packed (gzip) beside or instead of the plain ones; the page opens them itself, whatever the server knows. */
export async function fetchPacked(url: string): Promise<Response> {
  const z = await fetch(`${url}.gz`); if (z.ok && !(z.headers.get("content-type") ?? "").includes("html")) return new Response(z.body!.pipeThrough(new DecompressionStream("gzip")));
  const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`); return r;
}
