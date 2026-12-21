import { ShaderCodeCursor } from "@babylonjs/core/Engines/Processors/shaderCodeCursor";
import { WebGL2ShaderProcessor } from "@babylonjs/core/Engines/WebGL/webGL2ShaderProcessors";

interface Scan { parenthesisDepth: number; inBlockComment: boolean; inLineComment: boolean }

/**
 * Before a program goes to the card Babylon reads its text letter by letter, for brackets and comments. A hundred programs share most of their lines, and where the
 * browser doesn't compile what it runs, this took a second and a half of the loading: what a line does is worked out once and remembered.
 */
export function readLinesOnce(): void {
  const C = ShaderCodeCursor as unknown as { _ScanCode(scan: Scan, code: string): void }, full = C._ScanCode, known = new Map<string, number>();
  if (typeof full !== "function") return;
  C._ScanCode = (scan, code) => {
    if (scan.inLineComment || scan.inBlockComment || scan.parenthesisDepth) return full(scan, code);
    let is = known.get(code);
    if (is === undefined) {
      full(scan, code);
      known.set(code, scan.parenthesisDepth * 4 + (scan.inBlockComment ? 2 : 0) + (scan.inLineComment ? 1 : 0));
      return;
    }
    scan.parenthesisDepth = is >> 2; scan.inBlockComment = (is & 2) > 0; scan.inLineComment = (is & 1) > 0;
  };
}

/**
 * Whole numbers in a fragment shader have 16 bits unless it says otherwise, and what is worked out from them is rounded to half precision too: right of pixel 1024
 * "vec2(ivec2(gl_FragCoord.xy)) + 0.5" fell on the next pixel, so half of the reflections on a road were missing there, with a hard edge down the picture.
 */
export function wholeNumbersExact(): void {
  const P = WebGL2ShaderProcessor.prototype, was = P.postProcessor;
  P.postProcessor = function (code, defines, isFragment) {
    return was.call(this, isFragment ? code.replace("precision highp float;", "precision highp float; precision highp int;") : code, defines, isFragment);
  };
}
