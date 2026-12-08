import { spawn } from 'node:child_process';
import { writeFileSync } from 'node:fs';

const BIN = `${process.env.HOME}/.cache/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-linux64/chrome-headless-shell`;
const BASE = `file://${process.cwd()}/out/dashboard/index.html`;
const port = 9333;
const proc = spawn(BIN, ['--disable-gpu', '--no-sandbox', `--remote-debugging-port=${port}`, '--window-size=1440,900', 'about:blank'], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
await sleep(1500);
const targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
const ws = new WebSocket(targets[0].webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener('open', r, { once: true }));
let id = 0;
const pending = new Map();
ws.addEventListener('message', (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m.result); pending.delete(m.id); }
});
const send = (method, params = {}) => new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
await send('Page.enable');
await send('Runtime.enable');
async function evalJs(expr) {
  const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
  return r?.result?.value;
}
async function shot(name, hash, scrollExpr) {
  await send('Page.navigate', { url: BASE + hash });
  await sleep(2500);
  if (scrollExpr) await evalJs(scrollExpr);
  await sleep(600);
  const r = await send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(`shots-r9/${name}`, Buffer.from(r.data, 'base64'));
  console.log(name, 'scrollY=', await evalJs('window.scrollY'));
}
await shot('1-board.png', '', 'window.scrollTo(0,0)');
console.log('integrity:', await evalJs(`[...document.querySelectorAll('.ichk')].map(e=>e.textContent).join(' | ')`));
await shot('2-detail.png', '#detail=polymarket-international&farm=1', null);
await shot('3-tools.png', '#view=tools', `document.querySelector('.r9g').scrollIntoView()`);
await shot('4-compare.png', '#view=compare', `document.getElementById('r9-whatif').scrollIntoView()`);
ws.close();
proc.kill();
