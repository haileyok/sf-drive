// node tools/serve.mjs <folder> [port]: serves a built copy of the game on this machine only (127.0.0.1).
// With SF_REPORTS=<file> it also writes down what the page reports about itself (POST /report).
// Search engines are asked to leave it out. With SF_KEY set only a link with ?key=<SF_KEY> gets in; a cookie remembers it, and the key leaves the address bar.
import { createHash, timingSafeEqual } from "node:crypto";
import { createServer } from "node:http";
import { appendFile, readFile, stat } from "node:fs/promises";
import { join } from "node:path";
import { promisify } from "node:util";
import { brotliCompress, constants } from "node:zlib";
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

/** The page itself. A link shown elsewhere has a picture (og:image), and that needs a whole address: the one the page was asked for at. */
const ENGINE = "/share/engine/", pages = new Map(), pack = promisify(brotliCompress), HOST = /^[a-z0-9.-]{1,120}(?::\d{1,5})?$/i;
async function page(req, res) {
  const host = HOST.test(req.headers.host ?? "") ? req.headers.host.toLowerCase() : "127.0.0.1", file = join(root, req.url.startsWith(ENGINE) ? ENGINE : "", "index.html"), st = await stat(file), key = `${host} ${file} ${st.mtimeMs} ${st.size}`;
  let p = pages.get(key);
  if (!p) {
    const raw = Buffer.from((await readFile(file, "utf8")).replaceAll("https://__ORIGIN__", `${/^(127\.|localhost)/.test(host) ? "http" : "https"}://${host}`));
    p = { raw, br: await pack(raw, { params: { [constants.BROTLI_PARAM_QUALITY]: 6 } }), tag: `"${createHash("sha256").update(raw).digest("hex").slice(0, 16)}"` };
    pages.set(key, p);
    if (pages.size > 8) pages.delete(pages.keys().next().value);
  }
  const br = /\bbr\b/.test(req.headers["accept-encoding"] ?? ""), body = br ? p.br : p.raw;
  res.setHeader("Content-Type", "text/html; charset=utf-8"); res.setHeader("Cache-Control", "no-cache"); res.setHeader("Vary", "Accept-Encoding"); res.setHeader("ETag", p.tag);
  if (req.headers["if-none-match"] === p.tag) { res.statusCode = 304; return res.end(); }
  if (br) res.setHeader("Content-Encoding", "br");
  res.setHeader("Content-Length", body.length);
  res.end(req.method === "HEAD" ? undefined : body);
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
  if (/^\/(?:share\/engine\/)?(?:index\.html)?(?:\?|$)/.test(req.url) && (req.method === "GET" || req.method === "HEAD")) return void page(req, res).catch((e) => { console.error(req.url, e.message); res.statusCode = 500; res.end("error"); });
  void send(req, res, (e) => { res.statusCode = e ? 500 : 404; res.end(e ? "error" : "not found"); if (e) console.error(req.url, e.message); });
}).listen(Number(port), "127.0.0.1", () => console.log(`http://127.0.0.1:${port}/`));
