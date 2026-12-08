"""Локальный MVP: страница в браузере + POST /ask.

  python scripts/mvp.py
  открыть http://127.0.0.1:8765

Только localhost. FAQ синтетический, extractive, без LLM.
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.console import ensure_utf8_stdout  # noqa: E402

ensure_utf8_stdout()

from src.rag.agent import RagAgent  # noqa: E402
from src.rag.mvp import EXAMPLES, ask  # noqa: E402

HTML = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Первая линия — стенд</title>
<style>
  :root { --bg:#0f1419; --card:#1a222c; --ink:#e8eef4; --muted:#8b9aab; --line:#2a3542; }
  * { box-sizing: border-box; }
  body { margin:0; font: 16px/1.45 system-ui, Segoe UI, sans-serif; background:var(--bg); color:var(--ink); }
  main { max-width: 720px; margin: 0 auto; padding: 28px 18px 48px; }
  h1 { font-size: 1.35rem; font-weight: 650; margin: 0 0 6px; }
  .sub { color: var(--muted); margin: 0 0 22px; font-size: .95rem; }
  textarea { width:100%; min-height: 88px; padding:12px; border-radius:10px; border:1px solid var(--line);
    background:#12181f; color:var(--ink); font: inherit; resize: vertical; }
  .row { display:flex; gap:10px; flex-wrap:wrap; margin: 12px 0 8px; }
  button { background:#2f6fed; color:#fff; border:0; border-radius:8px; padding:10px 16px; font: inherit; cursor:pointer; }
  button:disabled { opacity:.55; cursor:wait; }
  .chip { background:transparent; color:var(--muted); border:1px solid var(--line); padding:6px 10px; font-size:.85rem; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; margin-top:18px; white-space:pre-wrap; }
  .badge { display:inline-block; padding:3px 10px; border-radius:999px; font-size:.85rem; font-weight:600; margin-right:8px; }
  .answer { background:#1e4d32; color:#b6f0c8; }
  .answer_disc { background:#1e4038; color:#b6f0d8; }
  .escalate { background:#4a3a16; color:#f0d48a; }
  .refuse { background:#4a1e24; color:#f0a8b0; }
  .clarify { background:#1e3a4a; color:#a8d8f0; }
  .meta { color:var(--muted); font-size:.9rem; margin: 8px 0 12px; }
  .cite { font-family: ui-monospace, Consolas, monospace; font-size:.85rem; color:#9ec0e0; }
  .warn { color:#c9a227; font-size:.85rem; margin-top: 20px; }
</style>
</head>
<body>
<main>
  <h1>Первая линия банка</h1>
  <p class="sub">Стенд. База — синтетический FAQ, не боевой контакт-центр.</p>
  <textarea id="q" placeholder="Напишите вопрос…"></textarea>
  <div class="row">
    <button id="go" type="button">Спросить</button>
  </div>
  <div class="row" id="ex"></div>
  <div id="out"></div>
  <p class="warn">Не вводите настоящие паспортные данные, номера карт и чужие счета.</p>
</main>
<script>
const EXAMPLES = __EXAMPLES__;
const ex = document.getElementById('ex');
EXAMPLES.forEach(t => {
  const b = document.createElement('button');
  b.className = 'chip';
  b.type = 'button';
  b.textContent = t;
  b.onclick = () => { document.getElementById('q').value = t; };
  ex.appendChild(b);
});
const go = document.getElementById('go');
async function send() {
  const q = document.getElementById('q').value.trim();
  if (!q) return;
  go.disabled = true;
  try {
    const r = await fetch('/ask', { method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ query: q }) });
    const d = await r.json();
    const cls = d.action || 'escalate';
    document.getElementById('out').innerHTML =
      '<div class="card">' +
      '<span class="badge ' + cls + '">' + (d.action_label || d.action) + '</span>' +
      '<div class="meta">' + (d.reason_label || d.reason) +
      ' · уверенность поиска ' + d.p_hat + ' · риск ' + d.risk + '</div>' +
      (d.citations && d.citations.length ? '<div class="cite">' + d.citations.join(', ') + '</div>' : '') +
      '<div style="margin-top:10px">' + (d.text || '').replace(/</g,'&lt;') + '</div></div>';
  } catch (e) {
    document.getElementById('out').textContent = 'Ошибка: ' + e;
  }
  go.disabled = false;
}
go.onclick = send;
document.getElementById('q').addEventListener('keydown', e => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) send();
});
</script>
</body>
</html>
"""


def _html() -> bytes:
    body = HTML.replace("__EXAMPLES__", json.dumps(list(EXAMPLES), ensure_ascii=False))
    return body.encode("utf-8")


def make_handler(agent: RagAgent):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in {"/", "/index.html"}:
                self._send(200, _html(), "text/html; charset=utf-8")
                return
            self._send(404, b"not found", "text/plain; charset=utf-8")

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path != "/ask":
                self._send(404, b"not found", "text/plain; charset=utf-8")
                return
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b""
            query = ""
            ctype = self.headers.get("Content-Type", "")
            if "application/json" in ctype:
                try:
                    query = str(json.loads(raw.decode("utf-8")).get("query") or "")
                except json.JSONDecodeError:
                    self._send(400, json.dumps({"error": "bad json"}).encode("utf-8"), "application/json")
                    return
            else:
                query = parse_qs(raw.decode("utf-8")).get("query", [""])[0]
            payload = ask(agent, query)
            self._send(200, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    return Handler


def _build_agent(*, disclaimer: bool) -> RagAgent:
    params = None
    if disclaimer:
        params = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
        params.setdefault("disclaimer", {})["enable"] = True
    return RagAgent.from_files(embedder="hashing", params=params)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MVP первой линии в браузере.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument(
        "--disclaimer",
        action="store_true",
        help="включить answer_disc в памяти (yaml disclaimer.enable остаётся false)",
    )
    args = p.parse_args(argv)
    agent = _build_agent(disclaimer=bool(args.disclaimer))
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(agent))
    print(f"MVP: http://{args.host}:{args.port}")
    if args.disclaimer:
        print("Режим: answer_disc включён в памяти (--disclaimer).")
    print("Остановка: Ctrl+C")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
