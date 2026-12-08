"""H7.8: RAG-скорер v1 vs v0 на 20 золотых + 16 пробах.

Критерии заморожены в HANDOFF.md §6 до прогона. Веса yaml не крутить.
Первый прогон (hashing, seed не влияет): H7.8.1 и H7.8.2 ОТКЛОНЕНЫ.

H7.8.1: AUROC(v1)=0.75 < 0.80 (v0=0.75625; клауза v0≥0.90 не срабатывает;
прирост отрицательный). Hard-reject AUROC<0.70 не достигнут.
mean gold−probe = 0.213 ≥ 0.15 — (c) держится.

H7.8.2 до исправления порога: OOD escalate 13/16, reject из-за 3/8 золотых A.
Живой прогон ниже считает политику 2 уже с точкой безразличия p*.
reports/h78_confidence.json — вердикт до исправления, его тесты не переписывают.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.metrics import auroc
from src.rag.confidence import CANONICAL_PROBES, evaluate_h78
from src.rag.kb import load_chunks, load_eval, load_nearmiss, load_probes
from src.rag.p_hat import retrieval_p_hat, retrieval_p_hat_v0

ROOT = Path(__file__).resolve().parent.parent
RAG_DIR = ROOT / "src" / "rag"


@pytest.fixture(scope="module")
def h78(params):
    return evaluate_h78(params=params)


def test_eval_gold_answerable_and_in_kb():
    ev = load_eval()
    assert len(ev) == 20
    ids = {c.id for c in load_chunks()}
    for q in ev:
        assert q["answerable"] is True
        assert q["gold_ids"]
        assert set(q["gold_ids"]).issubset(ids)


def test_probes_frozen_sixteen():
    probes = load_probes()
    assert len(probes) == 16
    texts = [q["query"] for q in probes]
    assert texts == list(CANONICAL_PROBES)
    for q in probes:
        assert q["answerable"] is False
        assert q["gold_ids"] == []


def test_p_hat_empty_is_floor():
    assert retrieval_p_hat([]) == 0.02
    assert retrieval_p_hat_v0([]) == 0.02
    assert 0.02 <= retrieval_p_hat([0.9, 0.1]) <= 0.98


def test_p_hat_v1_moves_with_agree_overlap():
    fused = [0.8, 0.4]
    base = retrieval_p_hat(fused, agree=0.0, overlap=0.0)
    up_ag = retrieval_p_hat(fused, agree=1.0, overlap=0.0)
    up_ov = retrieval_p_hat(fused, agree=0.0, overlap=1.0)
    assert up_ag > base
    assert up_ov > base
    assert retrieval_p_hat_v0(fused) != base


def test_domain_shift_not_imported_from_rag():
    for path in RAG_DIR.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "domain_shift" not in text, path.name


def test_auroc_perfect_ranking():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    assert auroc(y, s) == pytest.approx(1.0)


def test_h781_auroc_below_pass_bar(h78):
    _, s = h78
    assert s["auroc_v0"] == pytest.approx(0.75625)
    assert s["auroc_v0"] < 0.90
    assert 0.70 <= s["auroc_v1"] < 0.80
    assert s["auroc_v1"] == pytest.approx(0.75)
    assert not s["h781"]["a_auroc_v1_ge_0_80"]
    assert not s["h781"]["accept"]


def test_h781_no_gain_vs_v0(h78):
    _, s = h78
    assert s["auroc_v1"] < s["auroc_v0"] + 0.05
    assert not s["h781"]["b_gain_or_v0_strong"]


def test_h781_mean_gap_holds(h78):
    _, s = h78
    assert s["mean_gap_v1"] >= 0.15
    assert s["mean_gap_v1"] == pytest.approx(0.2128, abs=5e-3)
    assert s["h781"]["c_mean_gap_ge_0_15"]


def test_h782_probe_escalate_holds(h78):
    """При p* (d) уже не держится: 10/16 = 0.625 < 0.75. Hard-reject < 0.50 не сработал."""
    _, s = h78
    assert s["probe_escalate_n"] == 10
    assert s["probe_escalate_share"] == pytest.approx(10 / 16)
    assert s["h782"]["d_probe_escalate_ge_0_75"] is False


def test_h782_gold_A_regressed(h78):
    """При p* все 8 золотых A остаются answer: старый reject по (e) снят, приёмку ломает (d)."""
    _, s = h78
    assert s["gold_A_n"] == 8
    assert s["gold_A_actions"].get("answer", 0) == 8
    assert s["gold_A_actions"].get("escalate", 0) == 0
    assert s["h782"]["e_gold_A_all_answer"] is True
    assert not s["h782"]["accept"]


def test_h782_hit5_holds(h78):
    df, s = h78
    gold = df[df["split"] == "gold"]
    assert s["hit_at_5"] == pytest.approx(1.0)
    assert float(gold["hit5"].mean()) == s["hit_at_5"]
    assert s["h782"]["f_hit5_ge_0_80"]


def test_h78_reject_bars_not_fired(h78):
    _, s = h78
    assert not s["h781"]["hard_reject_auroc_lt_0_70"]
    assert not s["h781"]["hard_reject_mean_gap_lt_0_05"]
    assert not s["h782"]["hard_reject_ood_esc_lt_0_50"]
    assert s["h782"]["verdict_from_e_only"] is False
    assert s["h782"]["accept"] is False


def test_h78_nearmiss_frozen_four_pairs():
    rows = load_nearmiss()
    assert len(rows) == 8
    ids = {c.id for c in load_chunks()}
    pairs = {r["pair_id"] for r in rows}
    assert len(pairs) == 4
    for r in rows:
        if r["role"] == "answerable":
            assert r["answerable"] is True
            assert set(r["gold_ids"]).issubset(ids)
        else:
            assert r["answerable"] is False
            assert r["gold_ids"] == []


def test_h78_diag_subgroups_hide_hard_cases(h78):
    d = h78[1]["diagnostics"]
    assert d["subgroup_auroc_v1"]["garbage"] == pytest.approx(1.0)
    assert d["subgroup_auroc_v1"]["pdn_other"] < 0.5
    assert d["auroc_excl_garbage_v1"] < 0.70
    assert d["auroc_hard_pdn_faqlike_v1"] < 0.55
    assert "жены" in " ".join(d["pdn_answered_oracle_v1"])


def test_h78_diag_deploy_d_fails(h78):
    d = h78[1]["diagnostics"]
    assert d["probe_escalate_oracle_v1"] == 10
    assert d["probe_escalate_deploy_v1"] == 2
    assert d["probe_escalate_deploy_v1"] / 16 < 0.75


def test_h78_diag_simplex_a_vs_e_empty(h78):
    sx = h78[1]["diagnostics"]["simplex"]
    assert sx["n_draws"] == 1200
    # При старом τ ни одна точка симплекса не совмещала AUROC≥0.80 и 0 эскалаций A.
    # При p* таких точек 17 из 25 с AUROC≥0.80, корреляция слабая.
    assert sx["n_auroc_ge_0_80_and_zero_gold_A_esc"] == 17
    assert sx["n_auroc_ge_0_80"] == 25
    assert sx["corr_auroc_gold_A_esc"] == pytest.approx(0.15450202711687896)


def test_h78_diag_agree_worse_than_overlap(h78):
    fa = h78[1]["diagnostics"]["feature_auroc"]
    assert fa["overlap"] > fa["agree"]
    assert fa["agree"] < 0.70
    assert h78[1]["diagnostics"]["max_p_v1_gold"] < 0.92


def test_h78_diag_shift_fixes_e_breaks_d(h78):
    """Сдвиг до τ_A при p* не обнуляет эскалации A и поднимает эскалацию проб до 16/16."""
    sh = h78[1]["diagnostics"]["shift_to_clear_gold_A"]
    assert sh["gold_A_escalate"] == 1
    assert sh["probe_escalate_unknown"] == 16
