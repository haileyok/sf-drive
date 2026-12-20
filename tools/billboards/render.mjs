#!/usr/bin/env node
// Draws the billboards: tools/gpu.sh node tools/billboards/render.mjs   (fonts: @fontsource packages in RAW/fonts)
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";
import { BULLETINS, CHATS, POSTERS } from "./ads.mjs";
if (!process.env.GPU_JOB) { console.error("run this through tools/gpu.sh"); process.exit(2); }
const here = dirname(fileURLToPath(import.meta.url)), out = join(here, "../../public/assets/billboards"), fonts = join(homedir(), "scratch-ref/sf-drive/raw/fonts");
mkdirSync(out, { recursive: true });

let css = "";
for (const d of readdirSync(fonts)) {
  const family = d.split("-").map((w) => ({ ibm: "IBM", dm: "DM" })[w] ?? w[0].toUpperCase() + w.slice(1)).join(" ");
  for (const f of readdirSync(join(fonts, d, "files"))) {
    const m = /-latin-(\d+)-(normal|italic)\.woff2$/.exec(f);
    if (m && !/latin-ext/.test(f)) css += `@font-face{font-family:"${family}";font-weight:${m[1]};font-style:${m[2]};src:url(data:font/woff2;base64,${readFileSync(join(fonts, d, "files", f)).toString("base64")})}\n`;
  }
}
const rnd = (s) => () => ((s = (s * 16807) % 2147483647) - 1) / 2147483646;
const esc = (t) => t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/\n/g, "<br>");
// simple marks made of circles, arcs and bars
function mark(r, c, s) {
  const k = Math.floor(r() * 8), h = s / 2;
  const g = [
    `<circle cx="${h}" cy="${h}" r="${h * 0.9}"/><circle cx="${h * 1.3}" cy="${h}" r="${h * 0.42}" fill="var(--bg)"/>`,
    `<path d="M0 ${s}A${s} ${s} 0 0 1 ${s} 0V${h}A${h} ${h} 0 0 0 ${h} ${s}Z"/>`,
    `<rect width="${s * 0.28}" height="${s}"/><rect x="${s * 0.36}" y="${s * 0.3}" width="${s * 0.28}" height="${s * 0.7}"/><rect x="${s * 0.72}" y="${s * 0.55}" width="${s * 0.28}" height="${s * 0.45}"/>`,
    `<path d="M${h} 0L${s} ${s}H0Z"/>`,
    `<rect width="${h * 0.92}" height="${h * 0.92}"/><circle cx="${h * 1.54}" cy="${h * 0.46}" r="${h * 0.46}"/><circle cx="${h * 0.46}" cy="${h * 1.54}" r="${h * 0.46}"/><rect x="${h * 1.08}" y="${h * 1.08}" width="${h * 0.92}" height="${h * 0.92}"/>`,
    `<path d="M0 0H${s}V${s * 0.3}H${s * 0.3}V${s}H0Z"/>`,
    `<circle cx="${h}" cy="${h}" r="${h * 0.8}" fill="none" stroke="${c}" stroke-width="${s * 0.18}"/>`,
    `<path d="M0 ${h}Q${h / 2} ${-h * 0.3} ${h} ${h}T${s} ${h}V${s}H0Z"/>`,
  ][k];
  return `<svg width="${s}" height="${s}" fill="${c}" viewBox="0 0 ${s} ${s}">${g}</svg>`;
}
function page([co, line, small, layout, font, bg, ink, accent], W, H, seed) {
  const r = rnd(seed * 7919 + 17), tall = H > W, u = Math.min(H, W) / 100;
  const heavy = /Anton|Archivo Black|DM Serif|Instrument/.test(font) ? 400 : /Fraunces|Playfair/.test(font) ? 600 : /Mono/.test(font) ? 500 : 700;
  const logo = `<div class="logo">${mark(r, "var(--acc)", 9 * u)}<span>${esc(co)}</span></div>`, sm = small ? `<div class="small">${esc(small)}</div>` : "";
  let art = "", text = `<h1>${esc(line)}</h1>`, cls = layout, fit = tall ? [0.84, 0.5] : [0.8, 0.62];
  if (layout === "orb") {
    art = `<div class="orb"></div>`;
    fit = tall ? [0.84, 0.4] : [0.56, 0.66];
  } else if (layout === "nodes") {
    const p = Array.from({ length: 26 }, () => [W * (0.56 + 0.42 * r()), H * (0.08 + 0.84 * r()), (0.8 + 3.2 * r() ** 2) * u]);
    let s = "";
    p.forEach((a, i) => p.slice(i + 1).forEach((b) => { if (Math.hypot(a[0] - b[0], a[1] - b[1]) < 34 * u) s += `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}"/>`; }));
    art = `<svg class="full" stroke="${accent}" stroke-width="${0.35 * u}" fill="${accent}">${s}${p.map((a) => `<circle cx="${a[0]}" cy="${a[1]}" r="${a[2]}"/>`).join("")}</svg>`;
    fit = [0.5, 0.62];
  } else if (layout === "chat") {
    const q = CHATS[co];
    art = `<div class="chat">${q.map((t, i) => `<p class="${i % 2 ? "me" : ""}">${t}</p>`).join("")}</div>`;
    fit = tall ? [0.84, 0.36] : [0.52, 0.62];
  } else if (layout === "chart") {
    const n = tall ? 7 : 9, x0 = tall ? 0.08 : 0.6, w = tall ? 0.84 : 0.34, base = tall ? 0.86 : 0.84, top = tall ? 0.34 : 0.66;
    art = `<svg class="full">${Array.from({ length: n }, (_, i) => { const h = H * top * (0.12 + 0.88 * ((i + 1) / n) ** 2.6); return `<rect x="${W * (x0 + (w * i) / n)}" y="${H * base - h}" width="${(W * w) / n - 1.6 * u}" height="${h}" fill="${i === n - 1 ? accent : ink}" opacity="${i === n - 1 ? 1 : 0.16}"/>`; }).join("")}</svg>`;
    fit = tall ? [0.84, 0.34] : [0.5, 0.62];
  } else if (layout === "repeat") {
    text = `<div class="rep">${Array.from({ length: tall ? 9 : 5 }, (_, i) => `<div style="opacity:${1 - i * 0.19}">${esc(line)}</div>`).join("")}</div>`;
  } else if (layout === "split") {
    const [a, b] = line.split(/(?<=\.) /);
    text = `<div class="half a"><h2>${esc(a)}</h2></div><div class="half b"><h2>${esc(b ?? "")}</h2></div>`;
  } else if (layout === "window") {
    art = `<svg class="full"><g fill="none" stroke="#fbf8f0" stroke-width="${2.6 * u}">${[0.6, 0.74, 0.88].map((x, i) => `<rect x="${W * x}" y="${H * 0.14}" width="${W * 0.115}" height="${H * 0.72}" fill="${["#8fb9cc", "#a9cbd8", "#c9dbdc"][i]}"/><path d="M${W * x} ${H * 0.5}h${W * 0.115}"/>`).join("")}</g><path d="M${W * 0.6} ${H * 0.8}q${W * 0.1} ${-H * 0.22} ${W * 0.2} ${-H * 0.05}t${W * 0.195} ${-H * 0.06}v${H * 0.17}h${-W * 0.395}z" fill="${accent}" opacity=".75"/></svg>`;
    fit = [0.5, 0.62];
  } else if (layout === "sheet") {
    let g = "";
    for (let i = 0; i <= 14; i++) g += `<path d="M${W * (0.02 + i * 0.07)} 0V${H}"/>`;
    for (let i = 0; i <= 9; i++) g += `<path d="M0 ${H * i * 0.12}H${W}"/>`;
    art = `<svg class="full" stroke="#cfd8d2" stroke-width="${0.35 * u}" fill="none">${g}<rect x="${W * 0.02}" y="${H * 0.24}" width="${W * 0.7}" height="${H * 0.36}" stroke="${accent}" stroke-width="${1.1 * u}" fill="#fff"/></svg>`;
    fit = [0.66, 0.32]; cls = "sheet";
  } else if (layout === "hill") {
    art = `<svg class="full"><path d="M${W * 0.35} ${H}L${W} ${H * 0.18}V${H}Z" fill="${ink}"/><g transform="translate(${W * 0.79} ${H * 0.352}) rotate(${(-Math.atan2(H * 0.82, W * 0.65) * 180) / Math.PI})" fill="${bg}"><rect y="${-9 * u}" width="${22 * u}" height="${7 * u}" rx="${2 * u}" fill="${ink}"/><circle cx="${5 * u}" cy="${-2 * u}" r="${2.6 * u}" fill="${ink}"/><circle cx="${17 * u}" cy="${-2 * u}" r="${2.6 * u}" fill="${ink}"/></g></svg>`;
    fit = [0.55, 0.56];
  } else if (layout === "arrow") {
    art = `<svg class="full" fill="none" stroke="${accent}"><rect x="${2.5 * u}" y="${2.5 * u}" width="${W - 5 * u}" height="${H - 5 * u}" rx="${6 * u}" stroke-width="${1.4 * u}"/><path d="M${W * 0.86} ${H * 0.74}L${W * 0.93} ${H * 0.28}M${W * 0.93} ${H * 0.28}l${-7 * u} ${10 * u}M${W * 0.93} ${H * 0.28}l${4 * u} ${12 * u}" stroke-width="${5 * u}"/></svg>`;
    fit = [0.74, 0.6];
  } else if (layout === "terminal") text = `<div class="term"><h1><b>$</b> ${esc(line)}<i></i></h1></div>`;
  else if (layout === "tiny") fit = [0.5, 0.2];
  else if (layout === "giant") fit = tall ? [0.94, 0.74] : [0.78, 0.84];
  return `<!doctype html><style>${css}
  *{margin:0;box-sizing:border-box}body{width:${W}px;height:${H}px;background:${bg};color:${ink};font-family:"${font}";font-weight:${heavy};overflow:hidden;position:relative;--bg:${bg};--acc:${accent}}
  h1{font-weight:inherit;line-height:${/Anton/.test(font) ? 1.02 : 1.04};letter-spacing:${/Inter|Grotesk|Unbounded|Syne|Bricolage/.test(font) ? "-.03em" : "-.01em"};position:absolute;left:${tall ? 8 : 4.5 * (H / W) * 1.6 + 1}%;top:${tall ? 7 : 11}%;width:${fit[0] * 100}%;text-wrap:balance;z-index:2}
  .full{position:absolute;inset:0;width:100%;height:100%}
  .foot{position:absolute;left:${tall ? 8 : 3.4}%;right:${tall ? 8 : 3.4}%;bottom:${tall ? 6 : 9}%;display:flex;z-index:3;${tall ? `flex-direction:column;gap:${2.5 * u}px` : `align-items:baseline;justify-content:${/orb|nodes|chart|window|chat/.test(layout) ? "flex-start" : "space-between"};gap:${7 * u}px`}}
  .logo{white-space:nowrap;display:flex;align-items:center;gap:${2.4 * u}px;font:600 ${8 * u}px "Inter";letter-spacing:-.02em;color:${accent};z-index:3}
  .small{font:500 ${(tall ? 4.4 : 5.6) * u}px "Inter";opacity:.85}
  .tiny h1{left:0;right:0;margin:auto;top:${tall ? 40 : 38}%;text-align:center}.tiny .foot{flex-direction:column-reverse;align-items:center;gap:${4 * u}px}.tiny .logo{font-size:${5 * u}px}.tiny .logo svg{width:${5 * u}px;height:${5 * u}px}
  .giant h1{left:3%;top:7%}.giant .foot{justify-content:flex-end;align-items:flex-end}
  .orb .orb{position:absolute;width:${(tall ? 1.1 : 1.35) * Math.min(W, H)}px;aspect-ratio:1;border-radius:50%;right:${tall ? -10 : 2}%;${tall ? "bottom:12%" : "top:-18%"};background:radial-gradient(circle at 34% 30%,#fff 0,${accent} 26%,transparent 68%),radial-gradient(circle at 70% 72%,${accent},transparent 60%);filter:blur(${3 * u}px)}
  .chat .chat{position:absolute;${tall ? "left:8%;right:8%;bottom:17%" : "right:3.4%;width:36%;top:12%"};display:flex;flex-direction:column;gap:${3 * u}px;font:500 ${(tall ? 5.6 : 8) * u}px "Inter"}.chat p{align-self:flex-start;background:color-mix(in srgb,${ink} 14%,${bg});padding:${2.6 * u}px ${4.5 * u}px;border-radius:${5 * u}px}.chat p.me{align-self:flex-end;background:${accent};color:#fff}
  .rep{position:absolute;left:2%;top:5%;white-space:nowrap;font-size:${(tall ? 11 : 17) * u}px;line-height:1.06;letter-spacing:-.02em}.repeat .logo{background:${accent};color:${bg};--acc:${bg};padding:${2 * u}px ${4 * u}px}.repeat .foot{justify-content:flex-end}.repeat .small{display:none}
  .half{position:absolute;top:0;bottom:0;width:50%;padding:${9 * u}px ${8 * u}px}.half h2{font-weight:inherit;font-size:${17 * u}px;line-height:1.04;letter-spacing:-.03em;text-wrap:balance}.half.b{right:0;background:${accent};color:${bg}}
  .term h1 b{color:${accent};font-weight:inherit}.term h1 i{display:inline-block;width:.55em;height:1em;background:${accent};vertical-align:-.15em;margin-left:.15em}
  .sheet h1{top:28%;left:4%}.fog::after{content:"";position:absolute;inset:0;background:linear-gradient(0deg,transparent 10%,#dfe4e5cc 45%,#eef1f1 80%)}.fog h1{opacity:.62;filter:blur(${0.25 * u}px)}
  </style><body class="${cls}">${art}${text}<div class="foot">${logo}${sm}</div><script>
  const h=document.querySelector("h1");if(h){let a=${4 * u},b=${70 * u};for(let i=0;i<18;i++){const m=(a+b)/2;h.style.fontSize=m+"px";(h.scrollHeight<=${H * fit[1]}&&h.scrollWidth<=h.clientWidth+1)?a=m:b=m}h.style.fontSize=a+"px"}</script>`;
}
const browser = await chromium.launch({ channel: "chromium", headless: true, args: ["--disable-gpu"] });
const list = { bulletin: [], poster: [] };
for (const [name, ads, W, H, w, h] of [["bulletin", BULLETINS, 1756, 512, 2048, 512], ["poster", POSTERS, 704, 1024, 704, 1024]]) {
  const p = await browser.newPage({ viewport: { width: W, height: H } });
  for (const [i, ad] of ads.entries()) {
    await p.setContent(page(ad, W, H, i + (name === "poster" ? 100 : 0)));
    await p.evaluate(() => document.fonts.ready);
    await p.evaluate(() => { const s = document.querySelector("script"); (0, eval)("{" + s.textContent.replace("const h=", "let h=") + "}"); }); // again, now that the fonts are in
    const png = await p.screenshot();
    writeFileSync(join(out, `${name}_${i}.png`), png);
    list[name].push({ co: ad[0], line: ad[1] });
  }
  void w; void h;
}
writeFileSync(join(out, "ads.json"), JSON.stringify(list));
await browser.close();
console.log(list.bulletin.length, "bulletins", list.poster.length, "posters");
