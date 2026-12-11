// Runs the page's script with a fake DOM and a fetch the test controls; prints a
// JSON object of named checks. Args: <index.html> <bundles.json>.
import fs from "node:fs";
import vm from "node:vm";
const [, , htmlPath, bundlesPath] = process.argv;
const html = fs.readFileSync(htmlPath, "utf8");
const bundles = JSON.parse(fs.readFileSync(bundlesPath, "utf8"));
const payload = html.match(/<script id="viz-inline-data"[^>]*>([\s\S]*?)<\/script>/)[1];
const appCode = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].pop()[1];
class FakeEl {
  constructor(id) {
    this.id = id; this.innerHTML = ""; this.textContent = ""; this.value = "";
    this.hidden = false; this.style = {}; this.attrs = {}; this.listeners = {};
    const cls = new Set();
    this.classList = {
      toggle: (c, on) => ((on === undefined ? !cls.has(c) : on) ? cls.add(c) : cls.delete(c)),
      add: (c) => cls.add(c), remove: (c) => cls.delete(c), contains: (c) => cls.has(c),
    };
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] ?? null; }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
  querySelector() { return null; }
  querySelectorAll() { return []; }
}
const els = new Map();
const getEl = (id) => (els.has(id) || els.set(id, new FakeEl(id)), els.get(id));
getEl("viz-inline-data").textContent = payload;
const pending = [];
const fetch = (url) => new Promise((resolve, reject) => pending.push({
  url, fail: reject,
  ok: (body) => resolve({ ok: true, status: 200, json: async () => body }),
}));
const take = (url) => pending.splice(pending.findIndex((p) => p.url === url), 1)[0];
const winL = {};
const location = { hash: "" };
const window = { innerWidth: 1400, addEventListener: (ev, fn) => (winL[ev] ||= []).push(fn) };
const document = { documentElement: new FakeEl("root"), getElementById: getEl, addEventListener() {} };
vm.runInNewContext(appCode, { window, document, location, fetch, console, setTimeout });
const app = window.__VIZ_APP__;
const flush = () => new Promise((r) => setImmediate(r));
const st = () => getEl("run-status");
const hash = async (h) => { location.hash = h; (winL.hashchange || []).forEach((f) => f()); await flush(); };
const out = {};
await flush();
const [A, B] = app.state.runs.map((r) => r.run_id);
take(`runs/${A}.json`).ok(bundles[A]); await app.ready;
out.boot = app.state.bundle.meta.run_id === A && st().hidden
  && getEl("timeline-svg").innerHTML.includes("viz-mark");
delete app.state.bundles[A];
const pB = app.selectRun(B), pA = app.selectRun(A);
take(`runs/${A}.json`).ok(bundles[A]); await pA;
take(`runs/${B}.json`).ok(bundles[B]); await pB;
out.late_reply_dropped = app.state.bundle.meta.run_id === A && app.state.runId === A
  && getEl("run-select").value === A;
delete app.state.bundles[B];
const pF = app.selectRun(B);
take(`runs/${B}.json`).fail(new Error("offline")); await pF;
out.failed_load_cleared = app.state.bundle === null && !st().hidden
  && st().textContent.includes("offline") && getEl("timeline-svg").innerHTML === ""
  && getEl("subtitle-chips").innerHTML === "" && getEl("timeline-tables").innerHTML === "";
const pS = app.selectRun(B);
take(`runs/${B}.json`).ok({ schema: "viz_bundle/1", meta: { run_id: A, arms: ["agents"] } });
await pS;
out.schema_checked = app.state.bundle === null && st().textContent.includes("not a viz_bundle/1");
const pL = app.selectRun(B); await app.selectRun(A);
take(`runs/${B}.json`).fail(new Error("late")); await pL;
out.late_failure_ignored = app.state.bundle.meta.run_id === A && st().hidden;
await hash(`#r-${A}-status-quo`);
out.hash_arm = app.state.arm === "status_quo";
await hash("#r-nosuch");
out.bad_link = app.state.bundle === null && st().textContent.includes("No run nosuch");
console.log(JSON.stringify(out));
