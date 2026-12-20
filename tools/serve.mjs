// node tools/serve.mjs <folder> [port]: serves a built copy of the game on this machine only (127.0.0.1).
// With SF_KEY set, for use behind a tunnel: only a link with ?key=<SF_KEY> gets in; a cookie remembers it, and the key leaves the address bar.
import { createHash, timingSafeEqual } from "node:crypto";
import { createServer } from "node:http";
import { files } from "./static.mjs";
const [root, port = "5190"] = process.argv.slice(2), KEY = process.env.SF_KEY ?? "";
const send = files(root);
const sum = (s) => createHash("sha256").update(s).digest(), right = (s) => !!s && timingSafeEqual(sum(s), sum(KEY));

/** True when the request may go on; otherwise it has been answered. */
function allowed(req, res) {
  if (!KEY) return true;
  const u = new URL(req.url, "http://x"), given = u.searchParams.get("key");
  if (right(given)) {
    u.searchParams.delete("key");
    res.writeHead(302, { "Set-Cookie": `sfkey=${KEY}; Path=/; Max-Age=2592000; HttpOnly; Secure; SameSite=Lax`, Location: u.pathname.replace(/^\/+/, "/") + u.search, "Cache-Control": "no-store" });
    res.end();
    return false;
  }
  if (right(/(?:^|;\s*)sfkey=([^;]+)/.exec(req.headers.cookie ?? "")?.[1])) return true;
  res.writeHead(403, { "Content-Type": "text/plain; charset=utf-8", "Cache-Control": "no-store", "X-Robots-Tag": "noindex" });
  res.end("This page opens only with its full link.");
  return false;
}

createServer((req, res) => {
  try {
    if (!allowed(req, res)) return;
  } catch { res.statusCode = 400; return res.end(); }
  if (KEY) res.setHeader("X-Robots-Tag", "noindex");
  void send(req, res, (e) => { res.statusCode = e ? 500 : 404; res.end(e ? "error" : "not found"); if (e) console.error(req.url, e.message); });
}).listen(Number(port), "127.0.0.1", () => console.log(`http://127.0.0.1:${port}/`));
