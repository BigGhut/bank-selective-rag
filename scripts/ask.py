"""Стенд первой линии: вопрос → refuse/clarify/answer/answer_disc/escalate.

Синтетический FAQ, hashing retrieve, политика 2 (Чоу) после гейтов.
`answer_disc` появляется только при --disclaimer (opt-in §9j).
LLM не грузится, пока не передан --llm.

  python scripts/ask.py "какой у меня остаток по карте"
  python scripts/ask.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.console import ensure_utf8_stdout  # noqa: E402

ensure_utf8_stdout()

from src.rag.agent import RagAgent  # noqa: E402
from src.rag.llm import LlmGenerator, llm_config_from_params  # noqa: E402
from src.rag.mvp import ask  # noqa: E402


BANNER = (
    "Bank Selective RAG — стенд. FAQ синтетический, не боевой КЦ. "
    "Действия: refuse / clarify / answer / answer_disc / escalate; "
    "answer_disc — только при --disclaimer."
)


def _print_human(payload: dict) -> None:
    print(
        f"{payload['action_label']}  ({payload['action']})  "
        f"reason={payload['reason']}  p_hat={payload['p_hat']:.3f}  risk={payload['risk']}"
    )
    if payload.get("citations"):
        print("cite=" + ", ".join(payload["citations"][:5]))
    text = str(payload.get("text") or "").strip()
    if text:
        print(text)


def _build_agent(*, use_llm: bool, disclaimer: bool = False) -> RagAgent:
    params = None
    if disclaimer:
        params = yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))
        params.setdefault("disclaimer", {})["enable"] = True
    agent = RagAgent.from_files(embedder="hashing", params=params)
    if use_llm:
        cfg = llm_config_from_params(agent.params)
        agent.llm = LlmGenerator(cfg)
        agent.llm.load()
    return agent


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Селективный RAG-стенд (extractive).")
    p.add_argument("query", nargs="*", help="вопрос; без аргументов — REPL")
    p.add_argument("--json", action="store_true", help="одна JSON-строка на ответ")
    p.add_argument("--llm", action="store_true", help="GigaChat3 (медленно, нужен GPU/веса)")
    p.add_argument(
        "--disclaimer",
        action="store_true",
        help="включить answer_disc в памяти (yaml disclaimer.enable остаётся false)",
    )
    args = p.parse_args(argv)

    agent = _build_agent(use_llm=bool(args.llm), disclaimer=bool(args.disclaimer))
    query = " ".join(args.query).strip()

    def once(q: str) -> None:
        payload = ask(agent, q, use_llm=bool(args.llm) and agent.llm is not None)
        if args.json:
            print(json.dumps(payload, ensure_ascii=False))
        else:
            _print_human(payload)

    if query:
        once(query)
        return 0

    print(BANNER)
    print("Пустая строка — пропуск, quit/exit — выход.")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line.lower() in {"quit", "exit", "q"}:
            return 0
        once(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
