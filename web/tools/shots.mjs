// Several screenshots / probes in ONE Chromium window over CDP (see
// screenshot.mjs for why a real window):
//   node shots.mjs JOBS.json
// JOBS.json: [{url, expr, out?, width, height, dpr?, features?}, ...], run in
// order. `expr` is evaluated until it stops throwing (12 s at most), so it can
// just use what the page sets up. Prints one JSON line {i, value | error} per
// job and stops at the first error; `features` are emulated media features, e.g. {"prefers-color-scheme": "dark"}.
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
const jobs = JSON.parse(readFileSync(process.argv[2], "utf8"));
// Snap Chromium can only write under $HOME, outside of dot directories.
const profile = mkdtempSync(process.env.HOME + "/rillfacet_shots_");
const chrome = spawn("chromium", ["--remote-debugging-port=0", `--user-data-dir=${profile}`,
  "--enable-unsafe-webgpu", "--enable-features=Vulkan", "--no-first-run", "--no-default-browser-check",
  "--disable-background-timer-throttling", "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows",
  "--window-size=1280,900", "--window-position=3000,3000", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const pending = new Map();
let ws, id = 0, failed = false;
const send = (method, params = {}) => new Promise((res, rej) => {
  pending.set(++id, (d) => (d.error ? rej(new Error(`${method}: ${d.error.message}`)) : res(d.result)));
  ws.send(JSON.stringify({ id, method, params }));
});
try {
  const port = await new Promise((res, rej) => {
    let log = "";
    chrome.stderr.on("data", (d) => {
      const m = (log += d).match(/DevTools listening on ws:\/\/[^:]+:(\d+)/);
      if (m) res(m[1]);
    });
    chrome.on("exit", () => rej(new Error(`chromium exited: ${log.slice(-500)}`)));
    setTimeout(() => rej(new Error("chromium did not start")), 20000);
  });
  const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  ws = new WebSocket(pages.find((p) => p.type === "page").webSocketDebuggerUrl);
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    pending.get(d.id)?.(d);
    pending.delete(d.id);
  };
  await new Promise((r) => (ws.onopen = r));
  for (const [i, j] of jobs.entries()) {
    await send("Emulation.setDeviceMetricsOverride", { width: j.width, height: j.height, deviceScaleFactor: j.dpr ?? 1, mobile: false });
    await send("Emulation.setEmulatedMedia", { features: Object.entries(j.features ?? {}).map(([name, value]) => ({ name, value })) });
    await send("Page.navigate", { url: j.url });
    let r;
    for (let k = 0; k < 60; k++) {
      await sleep(200);
      r = await send("Runtime.evaluate", { expression: j.expr, awaitPromise: true, returnByValue: true });
      if (!r.exceptionDetails) break;
    }
    console.log(JSON.stringify(r.exceptionDetails ? { i, error: r.result.description ?? r.exceptionDetails.text } : { i, value: r.result.value }));
    if (r.exceptionDetails) {
      failed = true;
      break;
    }
    if (j.out) {
      const s = await send("Page.captureScreenshot", { format: "png" });
      writeFileSync(j.out, Buffer.from(s.data, "base64"));
    }
  }
} catch (e) {
  failed = true;
  console.log(JSON.stringify({ error: e.message }));
} finally {
  chrome.kill("SIGTERM");
  await sleep(500);
  rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
  process.exit(failed ? 1 : 0);
}
