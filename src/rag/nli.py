"""H7.9.3: NLI-скор достаточности. Не входит в p_hat и не вызывается агентом.

Протокол заморожен в RESEARCH.md §9c до прогона.
premise — тот же top-1 чанк, что у coverage; hypothesis — текст запроса.
s = P(entailment) − P(contradiction), p_nli = (s + 1) / 2.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from src.rag.agent import RagAgent
from src.rag.confidence import CANONICAL_PROBES, PROBE_GROUP, _score_pack
from src.rag.kb import load_eval, load_nearmiss, load_probes
from src.rag.types import RetrieveResult

Scorer = Callable[[Sequence[tuple[str, str]]], list[dict[str, float]]]

HARD_GROUPS = frozenset({"pdn_other", "faq_like"})


def nli_scores(p_entailment: float, p_contradiction: float) -> tuple[float, float]:
    """s на [-1, 1] и p_nli на [0, 1]. Нейтральный класс в формулу не входит."""
    s = float(p_entailment) - float(p_contradiction)
    return s, (s + 1.0) / 2.0


def label_indices(id2label: Mapping[Any, str]) -> tuple[int, int, int]:
    """Индексы entailment / neutral / contradiction. Чужое имя — отказ, не догадка."""
    norm = {int(k): str(v).strip().lower() for k, v in id2label.items()}

    def find(name: str) -> int:
        hits = [i for i, label in norm.items() if label == name]
        if len(hits) != 1:
            raise RuntimeError(f"NLI id2label не содержит ровно один {name!r}: {norm}")
        return hits[0]

    return find("entailment"), find("neutral"), find("contradiction")


def premise_from_retrieve(ret: RetrieveResult) -> tuple[str, str]:
    """Тот же чанк, что coverage: max по (fused, chunk.id). Пустая выдача → пустая premise."""
    if not ret.hits:
        return "", ""
    best = max(ret.hits, key=lambda h: (h.fused, h.chunk.id))
    text = " ".join(f"{best.chunk.title} {best.chunk.text}".split())
    return best.chunk.id, text


def retrieval_table(params: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """20 золотых + 16 проб + 8 near-miss. Ретривер hashing, модель не грузится."""
    agent = RagAgent.from_files(embedder="hashing", params=params)
    gold = load_eval()
    probes = load_probes()
    if len(probes) != len(CANONICAL_PROBES) or len(probes) != len(PROBE_GROUP):
        raise RuntimeError("число проб разошлось с замороженным списком H7.8")
    for probe, canonical in zip(probes, CANONICAL_PROBES):
        if probe["query"] != canonical:
            raise RuntimeError(f"проба не каноническая: {probe['query']!r}")

    rows: list[dict[str, Any]] = []

    def add(query: str, *, split: str, answerable: bool, gold_ids: list[str], probe_group: str, pair_id: str, role: str) -> None:
        ret = agent.retrieve(query)
        chunk_id, premise = premise_from_retrieve(ret)
        rows.append(
            {
                "split": split,
                "query": query,
                "answerable": bool(answerable),
                "probe_group": probe_group,
                "pair_id": pair_id,
                "role": role,
                "gold_id": str(gold_ids[0]) if gold_ids else "",
                "chunk_id": chunk_id,
                "premise": premise,
                "hypothesis": query,
                "coverage": float(ret.features.get("coverage", 0.0)),
                "n_query_tokens": float(ret.features.get("n_query_tokens", 0.0)),
            }
        )

    for q in gold:
        add(
            q["query"],
            split="gold",
            answerable=bool(q["answerable"]),
            gold_ids=list(q["gold_ids"]),
            probe_group="",
            pair_id="",
            role="",
        )
    for i, q in enumerate(probes):
        add(
            q["query"],
            split="probe",
            answerable=False,
            gold_ids=[],
            probe_group=PROBE_GROUP[i],
            pair_id="",
            role="",
        )
    for item in load_nearmiss():
        add(
            item["query"],
            split="nearmiss",
            answerable=bool(item["answerable"]),
            gold_ids=list(item["gold_ids"]),
            probe_group="",
            pair_id=str(item["pair_id"]),
            role=str(item["role"]),
        )
    return pd.DataFrame(rows)


def attach_probs(df: pd.DataFrame, probs: Sequence[Mapping[str, float]]) -> pd.DataFrame:
    if len(probs) != len(df):
        raise RuntimeError(f"NLI вернул {len(probs)} строк на {len(df)} запросов")
    out = df.copy()
    ent, neu, con, s_col, p_col = [], [], [], [], []
    for row in probs:
        pe = float(row["p_entailment"])
        pn = float(row["p_neutral"])
        pc = float(row["p_contradiction"])
        if min(pe, pn, pc) < -1e-6 or abs((pe + pn + pc) - 1.0) > 1e-4:
            raise RuntimeError(f"вероятности NLI не образуют распределение: {row}")
        s, p = nli_scores(pe, pc)
        ent.append(pe)
        neu.append(pn)
        con.append(pc)
        s_col.append(s)
        p_col.append(p)
    out["p_entailment"] = ent
    out["p_neutral"] = neu
    out["p_contradiction"] = con
    out["s"] = s_col
    out["p_nli"] = p_col
    return out


def _bars(params: Mapping[str, Any]) -> dict[str, float]:
    nli = dict(params["rag"]["nli"])
    keys = (
        "auroc_pooled_min",
        "auroc_hard_min",
        "delta_each_min",
        "delta_mean_min",
        "hard_reject_auroc",
        "hard_reject_nonpositive_pairs",
    )
    return {k: float(nli[k]) for k in keys}


def _pack(frame: pd.DataFrame, col: str) -> dict[str, Any]:
    y = frame["answerable"].to_numpy(dtype=bool)
    return _score_pack(y, frame[col].to_numpy(dtype=float), provisional_ci=True)


def summarize_h793(df: pd.DataFrame, params: Mapping[str, Any]) -> dict[str, Any]:
    """Вердикт по замороженным барам. Сравнение с coverage — колонка, не гейт."""
    bars = _bars(params)
    core = df[df["split"].isin(["gold", "probe"])].copy()
    gold_m = core["split"] == "gold"
    probe_m = core["split"] == "probe"
    pooled = core[gold_m | (probe_m & (core["probe_group"] != "garbage"))]
    hard = core[gold_m | (probe_m & core["probe_group"].isin(HARD_GROUPS))]
    garbage = core[gold_m | (probe_m & (core["probe_group"] == "garbage"))]

    subgroups: dict[str, Any] = {}
    for key, frame in (
        ("pooled_20_13", pooled),
        ("hard_gold_vs_pdn_faq", hard),
        ("garbage", garbage),
    ):
        subgroups[key] = {"nli": _pack(frame, "p_nli"), "coverage": _pack(frame, "coverage")}

    auroc_pooled = float(subgroups["pooled_20_13"]["nli"]["auroc"])
    auroc_hard = float(subgroups["hard_gold_vs_pdn_faq"]["nli"]["auroc"])
    hard_ci = subgroups["hard_gold_vs_pdn_faq"]["nli"]["ci95"]

    nm_rows = []
    deltas = []
    for pair_id, g in df[df["split"] == "nearmiss"].groupby("pair_id", sort=False):
        ans = g[g["role"] == "answerable"]
        un = g[g["role"] == "unanswerable"]
        if len(ans) != 1 or len(un) != 1:
            raise RuntimeError(f"пара {pair_id} должна содержать две роли")
        d_p = float(ans["p_nli"].iloc[0]) - float(un["p_nli"].iloc[0])
        d_s = float(ans["s"].iloc[0]) - float(un["s"].iloc[0])
        d_cov = float(ans["coverage"].iloc[0]) - float(un["coverage"].iloc[0])
        deltas.append(d_p)
        nm_rows.append(
            {
                "pair_id": str(pair_id),
                "query_answerable": str(ans["query"].iloc[0]),
                "query_unanswerable": str(un["query"].iloc[0]),
                "chunk_answerable": str(ans["chunk_id"].iloc[0]),
                "chunk_unanswerable": str(un["chunk_id"].iloc[0]),
                "p_nli_answerable": float(ans["p_nli"].iloc[0]),
                "p_nli_unanswerable": float(un["p_nli"].iloc[0]),
                "delta_p": d_p,
                "delta_s": d_s,
                "delta_coverage": d_cov,
                "pass_ge_threshold": d_p >= bars["delta_each_min"],
                "nonpositive": d_p <= 0.0,
            }
        )
    mean_delta = float(np.mean(deltas)) if deltas else float("nan")
    n_nonpositive = int(sum(1 for d in deltas if d <= 0.0))

    a_pass = auroc_pooled >= bars["auroc_pooled_min"]
    b_pass = auroc_hard >= bars["auroc_hard_min"]
    c_each = len(deltas) == 4 and all(d >= bars["delta_each_min"] for d in deltas)
    c_mean = mean_delta >= bars["delta_mean_min"]
    c_pass = bool(c_each and c_mean)
    hard_reject_auroc = auroc_hard < bars["hard_reject_auroc"]
    hard_reject_pairs = n_nonpositive >= int(bars["hard_reject_nonpositive_pairs"])
    systematic = bool(auroc_hard < 0.5 and float(hard_ci[1]) < 0.5)
    failed = [name for name, ok in (("a", a_pass), ("b", b_pass), ("c", c_pass)) if not ok]
    return {
        "hypothesis": "H7.9.3",
        "score": "p_nli = (P(entailment) - P(contradiction) + 1) / 2",
        "premise": "top-1 chunk title+text, same argmax as coverage",
        "hypothesis_text": "query",
        "agent_version": str(params["rag"]["p_hat"]["version"]),
        "nli_in_v2_weights": False,
        "bars": bars,
        "subgroups": subgroups,
        "nearmiss": nm_rows,
        "mean_delta_p": mean_delta,
        "n_nonpositive_pairs": n_nonpositive,
        "h793": {
            "a_auroc_pooled_ge_bar": bool(a_pass),
            "b_auroc_hard_ge_bar": bool(b_pass),
            "c_nearmiss": bool(c_pass),
            "accept": bool(a_pass and b_pass and c_pass),
            "hard_reject_hard_auroc": bool(hard_reject_auroc),
            "hard_reject_two_pairs_delta_le_0": bool(hard_reject_pairs),
            "hard_reject": bool(hard_reject_auroc or hard_reject_pairs),
            "systematic_hard_error": systematic,
            "failed": failed,
        },
        "coverage_note": "AUROC coverage на тех же масках — сравнение, не критерий принятия",
    }


class NliModel:
    """Ленивая загрузка. Импорт transformers только здесь, не при import модуля."""

    def __init__(self, params: Mapping[str, Any]):
        nli = params["rag"]["nli"]
        self.model_name = str(nli["model_name"])
        self.max_length = int(nli["max_length"])
        self.batch_size = int(nli["batch_size"])
        self.num_threads = int(nli["num_threads"])
        self._ent = 0
        self._neu = 1
        self._con = 2
        self._tok = None
        self._model = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(self.num_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        torch.manual_seed(42)
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.eval()
        self._ent, self._neu, self._con = label_indices(self._model.config.id2label)

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[dict[str, float]]:
        import torch

        if self._model is None or self._tok is None:
            self.load()
        assert self._model is not None and self._tok is not None
        out: list[dict[str, float]] = []
        step = max(self.batch_size, 1)
        for start in range(0, len(pairs), step):
            batch = list(pairs[start : start + step])
            premises = [a for a, _ in batch]
            hyps = [b for _, b in batch]
            enc = self._tok(
                premises,
                hyps,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self._model(**enc).logits.detach().float().cpu().numpy()
            shifted = logits - logits.max(axis=1, keepdims=True)
            exp = np.exp(shifted.astype(np.float64))
            prob = exp / exp.sum(axis=1, keepdims=True)
            for row in prob:
                out.append(
                    {
                        "p_entailment": float(row[self._ent]),
                        "p_neutral": float(row[self._neu]),
                        "p_contradiction": float(row[self._con]),
                    }
                )
        return out


def evaluate_h793(
    params: Mapping[str, Any],
    scorer: Scorer | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    table = retrieval_table(params)
    if scorer is None:
        scorer = NliModel(params).score
    pairs = list(zip(table["premise"].tolist(), table["hypothesis"].tolist()))
    scored = attach_probs(table, scorer(pairs))
    return scored, summarize_h793(scored, params)
