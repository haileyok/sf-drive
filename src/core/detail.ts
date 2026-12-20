/**
 * The scene may be drawn with fewer pixels than the picture that is made of it (post.ts). Textures would then show a coarser level of theirs, and
 * the finished picture would be soft. Every program of the scene therefore reads its textures as if its pixels were as small as the picture's:
 * two-argument reads get a bias, and derivatives shrink by the same share. What only one of the shifted frames shows, the averaging makes good.
 */
export function fineDetail(gl: WebGL2RenderingContext, share: number): void {
  if (share > 0.97) return;
  const bias = Math.log2(share).toFixed(3), k = share.toFixed(3), set = gl.shaderSource.bind(gl);
  gl.shaderSource = (shader, text) => {
    // programs of the scene know where in the world a pixel is; those of the picture chain don't
    const scene = text.startsWith("#version 300 es") && text.includes("vPositionW") && gl.getShaderParameter(shader, gl.SHADER_TYPE) === gl.FRAGMENT_SHADER;
    set(shader, scene ? finer(text, bias, k) : text);
  };
}

function finer(text: string, bias: string, k: string): string {
  const none = new Set([...text.matchAll(/sampler2DArrayShadow\s+(\w+)/g)].map((m) => m[1])); // these take no bias
  const find = /\btexture(?:2D|Cube)?\s*\(/g, out: string[] = [], ends: number[] = [];
  let from = 0;
  for (let m = find.exec(text); m; m = find.exec(text)) {
    let depth = 1, commas = 0, first = -1, i = find.lastIndex;
    for (; i < text.length && depth; i++) {
      const c = text.charCodeAt(i);
      if (c === 40 || c === 91) depth++;
      else if (c === 41 || c === 93) depth--;
      else if (c === 44 && depth === 1) { commas++; if (first < 0) first = i; }
    }
    if (commas !== 1 || depth || none.has(text.slice(find.lastIndex, first).trim())) continue;
    // calls inside this one are found later: only its end is written here
    ends.push(i - 1);
  }
  ends.sort((a, b) => a - b);
  for (const e of ends) { out.push(text.slice(from, e), `,${bias}`); from = e; }
  out.push(text.slice(from));
  const head = out.join(""), line = head.indexOf("\n") + 1;
  return `${head.slice(0, line)}#define dFdx(x) (${k}*dFdx(x))\n#define dFdy(x) (${k}*dFdy(x))\n#define fwidth(x) (${k}*fwidth(x))\n${head.slice(line)}`;
}
