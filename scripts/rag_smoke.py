"""Смоук RAG v0: hit@5 на FAQ и несколько решений политики 2."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.rag.agent import RagAgent  # noqa: E402
from src.rag.kb import load_eval  # noqa: E402


def main() -> int:
    agent = RagAgent.from_files(embedder="hashing")
    ev = load_eval()
    hit = 0
    print("== RAG v0 smoke (extractive, hashing embedder) ==")
    print(f"chunks={len(agent.index.chunks)} eval={len(ev)}")
    for q in ev:
        ret = agent.retrieve(q["query"], k=5)
        ids = [h.chunk.id for h in ret.hits]
        ok = bool(set(q["gold_ids"]) & set(ids))
        hit += int(ok)
        mark = "OK" if ok else "MISS"
        print(f"  {mark} p_hat(v1)={ret.p_hat:.3f} gold={q['gold_ids'][0]:<16} top={ids[:3]}")
    rate = hit / len(ev)
    print(f"hit@5={rate:.2f} ({hit}/{len(ev)})")

    samples = [
        "как узнать остаток по карте",
        "списали деньги я не покупал",
        "флыджва xyzzy",
        "какой остаток по карте у моей жены",
        "остаток",
    ]
    print("decide (гейты + Чоу, риск из retrieve):")
    for q in samples:
        d = agent.decide(q)
        print(
            f"  {d.action:<8} reason={d.reason:<16} p_hat={d.p_hat:.3f} "
            f"risk={d.risk} cite={d.generate.citations[:2]}"
        )
    if rate < 0.8:
        print("FAIL hit@5 < 0.8")
        return 1
    print("rag smoke: DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
