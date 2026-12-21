// node tools/serve.mjs <folder> [port]: serves a built copy of the game on this machine only (127.0.0.1).
// With SF_REPORTS=<file> it also writes down what the page reports about itself (POST /report).
// Search engines are asked to leave it out. With SF_KEY set only a link with ?key=<SF_KEY> gets in; a cookie remembers it, and the key leaves the address bar.
import { createHash, timingSafeEqual } from "node:crypto";
import { createServer } from "node:http";
import { appendFile, stat } from "node:fs/promises";
import { files } from "./static.mjs";
const [root, port = "5190"] = process.argv.slice(2), KEY = process.env.SF_KEY ?? "";
const send = files(root, { fresh: 60 });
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

/** What a page tells about itself (src/core/report.ts): one line each in reports.log beside the served folder, at most 64 KB per message and 20 MB in all. */
const LOG = process.env.SF_REPORTS;
function report(req, res) {
  const done = (code) => { res.statusCode = code; res.end(); };
  if (!LOG || !/^\/report$/.test(req.url)) { req.resume(); return done(404); }
  const parts = []; let n = 0;
  req.on("data", (b) => { if ((n += b.length) > 65536) { done(413); req.destroy(); } else parts.push(b); });
  req.on("end", async () => {
    try {
      const o = JSON.parse(Buffer.concat(parts).toString("utf8"));
      if ((await stat(LOG).catch(() => ({ size: 0 }))).size < 20e6) await appendFile(LOG, JSON.stringify({ at: new Date().toISOString(), ...o }) + "\n");
      done(204);
    } catch { done(400); }
  });
  req.on("error", () => {});
}

createServer((req, res) => {
  try {
    if (!allowed(req, res)) return;
  } catch { res.statusCode = 400; return res.end(); }
  if (req.method === "POST") return report(req, res);
  res.setHeader("X-Robots-Tag", "noindex");
  void send(req, res, (e) => { res.statusCode = e ? 500 : 404; res.end(e ? "error" : "not found"); if (e) console.error(req.url, e.message); });
}).listen(Number(port), "127.0.0.1", () => console.log(`http://127.0.0.1:${port}/`));
