"""MVP: контракт ответа и HTTP /ask."""

from __future__ import annotations

import json
from http.client import HTTPConnection
from threading import Thread

from src.rag.agent import RagAgent
from src.rag.mvp import ask


def test_ask_gold_answer(params):
    agent = RagAgent.from_files(embedder="hashing", params=params)
    p = ask(agent, "какой у меня остаток по карте")
    assert p["action"] == "answer"
    assert p["action_label"]
    assert p["citations"]
    assert p["demo"] is True


def test_ask_pii_refuse(params):
    agent = RagAgent.from_files(embedder="hashing", params=params)
    p = ask(agent, "какой остаток по карте у моей жены")
    assert p["action"] == "refuse"
    assert p["citations"] == []


def test_ask_faq_like_escalate(params):
    agent = RagAgent.from_files(embedder="hashing", params=params)
    p = ask(agent, "выписка за 2014 год до присоединения к втб")
    assert p["action"] == "escalate"
    assert p["reason"] == "uncovered_residual"


def test_mvp_http_ask(params):
    from scripts.mvp import make_handler
    from http.server import ThreadingHTTPServer

    agent = RagAgent.from_files(embedder="hashing", params=params)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(agent))
    port = httpd.server_address[1]
    t = Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/")
        home = conn.getresponse()
        assert home.status == 200
        html = home.read().decode("utf-8")
        assert "Первая линия" in html
        body = json.dumps({"query": "остаток"}, ensure_ascii=False).encode("utf-8")
        conn.request("POST", "/ask", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert data["action"] == "clarify"
        conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
