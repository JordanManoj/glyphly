// Draw planned training lines with headless Edge/Chrome (not shipped; run by maintainers).
//   node tools/render_lines.mjs arabic
// Reads bench/data/lines/jobs/<script>/*.json (from tools/line_data.py plan), writes
// bench/data/lines/pages/<script>/<n>.png and <n>.json (each line's text and pixel box).
// Pages already drawn are skipped, so a stopped run resumes.
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const script = process.argv[2];
const root = resolve(dirname(fileURLToPath(import.meta.url)), "..", "bench", "data", "lines");
const jobs = join(root, "jobs", script), pages = join(root, "pages", script), fonts = join(root, "fonts", script);
mkdirSync(pages, { recursive: true });
const BROWSERS = ["C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe", "/usr/bin/chromium", "/usr/bin/google-chrome"];
const browser = BROWSERS.find(existsSync);
const PORT = 9341;
const profile = mkdtempSync(join(tmpdir(), "glyphly-lines-"));
const proc = spawn(browser, ["--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
  "--hide-scrollbars", "--force-device-scale-factor=1", "--disable-gpu", "--allow-file-access-from-files",
  "about:blank"], { stdio: "ignore" });
const sleep = ms => new Promise(r => setTimeout(r, ms));

let targets = [];
for (let i = 0; i < 60 && !targets.length; i++) {
  try { targets = (await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json()).filter(t => t.type === "page"); } catch {}
  await sleep(200);
}
const ws = new WebSocket(targets[0].webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener("open", r));
let id = 0; const pending = new Map(); let loaded = false;
ws.addEventListener("message", m => {
  const d = JSON.parse(m.data);
  if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); }
  else if (d.method === "Page.loadEventFired") loaded = true;
});
const send = (method, params = {}) => new Promise(r => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const evaluate = async e => (await send("Runtime.evaluate", { expression: e, awaitPromise: true, returnByValue: true })).result?.result?.value;
await send("Page.enable");

const fontFaces = existsSync(fonts) ? readdirSync(fonts).filter(f => f.endsWith(".ttf")).map(f =>
  `@font-face{font-family:'F_${f.replace(/\W/g, "_")}';src:url('${pathToFileURL(join(fonts, f)).href}');}`).join("\n") : "";
const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");

let done = 0;
for (const file of readdirSync(jobs).filter(f => f.endsWith(".json")).sort()) {
  const stem = file.replace(".json", "");
  if (existsSync(join(pages, stem + ".json"))) continue;
  const lines = JSON.parse(readFileSync(join(jobs, file), "utf8"));
  const body = lines.map((l, i) => {
    const fam = l.kind === "file" ? `'F_${l.font.replace(/\W/g, "_")}'` : `'${l.font}'`;
    return `<div class="l" dir="${l.rtl ? "rtl" : "ltr"}"><span id="s${i}" style="font-family:${fam},serif;` +
      `font-size:${l.size}px;font-weight:${l.weight};word-spacing:${l.spacing || 0}em">${esc(l.text)}</span></div>`;
  }).join("");
  const html = `<!doctype html><html><head><meta charset="utf-8"><style>${fontFaces}
    html,body{margin:0;background:#fff;color:#111} body{padding:20px 40px;width:1900px}
    .l{white-space:nowrap;line-height:1.9;text-align:start}</style></head><body>${body}</body></html>`;
  const src = join(profile, "page.html");
  writeFileSync(src, html);
  loaded = false;
  await send("Page.navigate", { url: pathToFileURL(src).href });
  for (let i = 0; i < 100 && !loaded; i++) await sleep(50);
  await evaluate("document.fonts.ready.then(() => 1)");
  const info = await evaluate(`(() => { const out = []; for (let i = 0; i < ${lines.length}; i++) {
      const r = document.getElementById('s' + i).getBoundingClientRect();
      out.push([Math.floor(r.left), Math.floor(r.top), Math.ceil(r.right), Math.ceil(r.bottom)]); }
      return { boxes: out, h: Math.ceil(document.documentElement.scrollHeight) }; })()`);
  await send("Emulation.setDeviceMetricsOverride", { width: 1980, height: info.h, deviceScaleFactor: 1, mobile: false });
  const shot = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(join(pages, stem + ".png"), Buffer.from(shot.result.data, "base64"));
  writeFileSync(join(pages, stem + ".json"), JSON.stringify(lines.map((l, i) => ({ text: l.text, box: info.boxes[i] }))));
  if (++done % 50 === 0) console.log(`${done} pages`);
}
ws.close(); proc.kill();
console.log(`done: ${done} pages drawn`);
process.exit(0);
