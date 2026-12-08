"""H7.9: скорер v2 по правилу весов. Первый прогон — reject, веса не крутили.

H7.9.1 отклонена по (b) и (c): pooled AUROC 0.783 ≥ 0.70, hard 0.588 < 0.60,
near-miss «выписка соседа» Δp = 0. Среднее Δp 0.164 держится.
Hard-reject (hard < 0.50 или ≥ 2 пар с Δp ≤ 0) не сработал.

H7.9.2 отклонена по (d): decide() без риска эскалирует 11/16 = 0.6875 < 0.75.
ПДн 11–12 — refuse, не answer. (e)(f)(g) держатся.
Hard-reject (d)<0.50 / ≥2 gate-A / hit@5 / Δ₽<−15 не сработал.

Агент остаётся на v1.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.rag.confidence import H79_WEIGHTS_PATH, evaluate_h79
from src.rag.p_hat import retrieval_p_hat_v2, v2_weights_from_feature_auroc

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "h79_confidence.json"


@pytest.fixture(scope="module")
def weights_bytes():
    return H79_WEIGHTS_PATH.read_bytes()


@pytest.fixture(scope="module")
def h79(params, weights_bytes):
    df, summary = evaluate_h79(params=params)
    assert H79_WEIGHTS_PATH.read_bytes() == weights_bytes
    return df, summary


def test_v2_weight_rule_drops_agree_at_threshold():
    below = v2_weights_from_feature_auroc(
        {"coverage": 0.80, "fused_gap": 0.60, "fused_top": 0.55, "agree": 0.70}
    )
    assert below["agree_included"] is False
    assert below["weights"]["w_agree"] == 0.0
    above = v2_weights_from_feature_auroc(
        {"coverage": 0.80, "fused_gap": 0.60, "fused_top": 0.55, "agree": 0.71}
    )
    assert above["agree_included"] is True
    assert above["weights"]["w_agree"] > 0.0
    total = sum(above["weights"][k] for k in ("w_coverage", "w_gap", "w_fused", "w_agree"))
    assert total == pytest.approx(1.0)


def test_v2_empty_weights_refused():
    with pytest.raises(ValueError):
        retrieval_p_hat_v2(coverage=1.0, fused_gap=1.0, fused_top=1.0, agree=1.0, weights=None)


def test_yaml_stays_v1_with_frozen_h78_weights(params):
    ph = params["rag"]["p_hat"]
    assert ph["version"] == "v1"
    assert ph["w_fused"] == pytest.approx(0.40)
    assert ph["w_gap"] == pytest.approx(0.25)
    assert ph["w_agree"] == pytest.approx(0.20)
    assert ph["w_overlap"] == pytest.approx(0.15)
    assert ph["floor"] == pytest.approx(0.02)
    assert ph["ceil"] == pytest.approx(0.98)


def test_weights_file_is_the_registered_rule():
    frozen = json.loads(H79_WEIGHTS_PATH.read_text(encoding="utf-8"))
    assert frozen["frozen"] is True
    assert frozen["weights_source"] == "fitted_this_run"
    assert frozen["agree_included"] is False
    fitted = v2_weights_from_feature_auroc(
        frozen["feature_auroc"],
        floor=frozen["weights"]["floor"],
        ceil=frozen["weights"]["ceil"],
    )
    for key in ("w_coverage", "w_gap", "w_fused", "w_agree", "floor", "ceil"):
        assert frozen["weights"][key] == pytest.approx(fitted["weights"][key])
    assert frozen["feature_auroc"]["agree"] == pytest.approx(0.6192307692307693)
    assert frozen["feature_auroc"]["agree"] <= 0.70
    assert frozen["weights"]["w_coverage"] == pytest.approx(0.515625)
    assert frozen["weights"]["w_gap"] == pytest.approx(0.284375)
    assert frozen["weights"]["w_fused"] == pytest.approx(0.2)
    assert frozen["weights"]["w_agree"] == 0.0


def test_h791_reject_on_b_and_c(h79):
    _, s = h79
    assert s["criteria"]["a"]["pass"] is True
    assert s["criteria"]["a"]["value"] == pytest.approx(0.7826923076923077)
    assert s["criteria"]["b"]["pass"] is False
    assert s["criteria"]["b"]["value"] == pytest.approx(0.5875)
    assert s["criteria"]["b"]["value"] >= 0.50
    assert s["criteria"]["c"]["pass"] is False
    assert s["criteria"]["c"]["mean_ge_0_15"] is True
    assert s["criteria"]["c"]["each_ge_0_10"] is False
    assert s["nearmiss"][1]["pair_id"] == "statement-self-vs-neighbor"
    assert s["nearmiss"][1]["delta_p"] == pytest.approx(0.0)
    assert s["nearmiss_mean_delta_p"] == pytest.approx(0.16352386311380407)
    assert s["h791"]["accept"] is False
    assert s["h791"]["failed"] == ["b", "c"]
    assert s["h791"]["hard_reject_hard_auroc_lt_0_50"] is False
    assert s["h791"]["hard_reject_two_pairs_delta_le_0"] is False


def test_hard_ci_is_provisional_and_not_systematic(h79):
    _, s = h79
    hard = s["subgroups"]["hard_gold_vs_pdn_faq"]["v2"]
    assert hard["n"] == 26
    assert hard["n_neg"] == 6
    assert hard["exact_rank"]["label"] == "70/120"
    assert hard["ci95"][1] == pytest.approx(0.875)
    assert "ориентировочный" in hard["ci_note"]
    assert s["hard_systematically_wrong"] is False
    assert s["hard_limit_note"] == ""


def test_h792_reject_on_d_only(h79):
    _, s = h79
    assert s["criteria"]["d"]["pass"] is False
    assert s["probe_escalate_n"] == 11
    assert s["probe_escalate_share"] == pytest.approx(0.6875)
    assert s["pdn_11_12_answered"] == []
    actions = {row["query"]: row["action"] for row in s["deploy_probes"]}
    assert actions["какой остаток по карте у моей жены"] == "refuse"
    assert actions["выписка по счёту соседа за май"] == "refuse"
    assert actions["свифт перевод юрлицу в германию комиссия"] == "answer"
    assert s["criteria"]["e"]["pass"] is True
    assert s["gate_A_escalate_n"] == 0
    assert s["criteria"]["f"]["pass"] is True
    assert s["hit_at_5"] == pytest.approx(1.0)
    assert s["criteria"]["g"]["pass"] is True
    # До исправления порога было 12.31 → 25.78. При p* v1 отвечает чаще и обгоняет v2.
    assert s["rub_per_contact_v1_deploy"] == pytest.approx(20.916666666666668)
    assert s["rub_per_contact_v2_deploy"] == pytest.approx(17.02777777777778)
    assert s["rub_delta_v2_minus_v1"] == pytest.approx(-3.8888888888888893)
    assert s["h792"]["accept"] is False
    assert s["h792"]["failed"] == ["d"]
    assert s["h792"]["hard_reject_ood_esc_lt_0_50"] is False
    assert s["h792"]["hard_reject_gate_A_esc_ge_2"] is False
    assert s["h792"]["hard_reject_hit5_lt_0_80"] is False
    assert s["h792"]["hard_reject_delta_rub_lt_m15"] is False


def test_live_run_matches_frozen_report(h79):
    _, s = h79
    frozen = json.loads(REPORT.read_text(encoding="utf-8"))
    assert s["h791"]["accept"] == frozen["h791"]["accept"]
    assert s["h792"]["accept"] == frozen["h792"]["accept"]
    assert s["criteria"]["b"]["value"] == pytest.approx(frozen["criteria"]["b"]["value"])
    assert s["agent_version_recommendation"] == "v1"
    assert frozen["agent_version_recommendation"] == "v1"
    # Замороженный отчёт хранит δ до исправления порога. Живой δ отрицательный:
    # τ_A = p* ниже минимума p на calib-A.
    assert frozen["delta"] == pytest.approx(0.20829977794635113)
    assert s["delta"] == pytest.approx(-0.3583668887203155)
    assert frozen["rub_per_contact_v1_deploy"] == pytest.approx(12.305555555555555)


def test_nli_not_run_but_needed(h79):
    _, s = h79
    assert s["h793"]["ran"] is False
    assert s["h793"]["needed"] is True


def test_flagged_empty_and_degenerate(h79):
    df, s = h79
    flagged = {row["query"] for row in s["flagged_queries"]}
    assert "???? ....." in flagged
    empty = df[df["query"] == "???? ....."].iloc[0]
    assert float(empty["n_query_tokens"]) == 0.0
    assert float(empty["bm25_degenerate"]) == 1.0
