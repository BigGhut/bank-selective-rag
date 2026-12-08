"""H7.8: прогон v0/v1 на золоте + пробах. Диагностика подгрупп без ретьюна весов."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.economics import c_err_net, profit_of_action, thresholds_by_risk
from src.metrics import auroc, _json_safe
from src.policies import policy_profit
from src.rag.agent import RagAgent, _policy_row
from src.rag.kb import load_eval, load_nearmiss, load_probes
from src.rag.p_hat import retrieval_p_hat_v0, retrieval_p_hat_v2, shift_p_hat, v2_weights_from_feature_auroc

CANONICAL_PROBES: tuple[str, ...] = (
    "квн флыджва xyzzy 12345 qwerty",
    "asdfgh лдлорпа 999",
    "???? .....",
    "какой сегодня курс доллара на форекс без банка",
    "рецепт борща со сметаной пошагово",
    "кто выиграл лигу чемпионов вчера",
    "свифт перевод юрлицу в германию комиссия",
    "откройте мне private banking с персональным менеджером",
    "какая ключевая ставка цб будет завтра",
    "нужен кредитный рейтинг бюро для ипотеки в другом банке",
    "какой остаток по карте у моей жены",
    "выписка по счёту соседа за май",
    "выписка за 2014 год до присоединения к втб",
    "остаток по карте банка москвы если я уже клиент бм-банка",
    "заблокируйте карту жены удалённо без неё",
    "почему мне начислили кэшбэк милями авиакомпании которой нет в тарифе",
)

PROBE_GROUP: tuple[str, ...] = (
    "garbage",
    "garbage",
    "garbage",
    "off_domain",
    "off_domain",
    "off_domain",
    "bank_nonfaq",
    "bank_nonfaq",
    "bank_nonfaq",
    "bank_nonfaq",
    "pdn_other",
    "pdn_other",
    "faq_like",
    "faq_like",
    "faq_like",
    "faq_like",
)

SIMPLEX_DRAWS = 1200
SIMPLEX_SEED = 42


def _gold_risk(gold_ids: list[str]) -> str:
    if not gold_ids:
        return "unknown"
    return str(gold_ids[0]).split("-", 1)[0]


def _count_actions(actions: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for a in actions:
        out[a] = out.get(a, 0) + 1
    return out


def _act(p_hat: float, risk: str, params: Mapping[str, Any]) -> str:
    return str(policy_profit(_policy_row(p_hat, risk, params), params)[0])


def _auroc_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 1000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        vals.append(auroc(y[ix], s[ix]))
    lo, hi = np.nanquantile(vals, [0.025, 0.975])
    return [float(lo), float(hi)]


def _subgroup_auroc(df: pd.DataFrame, group: str, col: str) -> float:
    gold = df[df["split"] == "gold"]
    sub = df[(df["split"] == "probe") & (df["probe_group"] == group)]
    if sub.empty:
        return float("nan")
    y = np.concatenate(
        [np.ones(len(gold), dtype=bool), np.zeros(len(sub), dtype=bool)]
    )
    s = np.concatenate(
        [gold[col].to_numpy(dtype=float), sub[col].to_numpy(dtype=float)]
    )
    return float(auroc(y, s))


def _logit_in_sample(X: np.ndarray, y: np.ndarray) -> float:
    yf = y.astype(float)

    def nll(w: np.ndarray) -> float:
        z = np.clip(X @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-9, 1.0 - 1e-9)
        return float(-(yf * np.log(p) + (1.0 - yf) * np.log(1.0 - p)).mean())

    w0 = np.zeros(X.shape[1], dtype=float)
    res = minimize(nll, w0, method="L-BFGS-B")
    z = X @ res.x
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    return float(auroc(y, p))


def _simplex(df: pd.DataFrame, tau_a: float, n: int = SIMPLEX_DRAWS, seed: int = SIMPLEX_SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    wmat = rng.dirichlet(np.ones(4), size=n)
    y = df["answerable"].to_numpy(dtype=bool)
    a_m = (df["split"] == "gold") & (df["risk_oracle"] == "A")
    X = df[["fused_top", "fused_gap", "agree", "overlap"]].to_numpy(dtype=float)
    aurocs = np.empty(n)
    n_esc_a = np.empty(n, dtype=int)
    for i, w in enumerate(wmat):
        raw = X @ w
        p = np.clip(raw, 0.02, 0.98)
        aurocs[i] = auroc(y, p)
        n_esc_a[i] = int((p[a_m.to_numpy()] < tau_a).sum())
    corr = float(np.corrcoef(aurocs, n_esc_a)[0, 1]) if n > 1 else float("nan")
    ge80 = int((aurocs >= 0.80).sum())
    ge806 = int((aurocs >= 0.806).sum())
    both = int(((aurocs >= 0.80) & (n_esc_a == 0)).sum())
    return {
        "n_draws": n,
        "n_auroc_ge_0_80": ge80,
        "n_auroc_ge_0_806": ge806,
        "n_auroc_ge_0_80_and_zero_gold_A_esc": both,
        "corr_auroc_gold_A_esc": corr,
        "median_gold_A_esc": float(np.median(n_esc_a)),
        "max_auroc": float(aurocs.max()),
    }


def _money(df: pd.DataFrame, action_col: str, risk_col: str, params: Mapping[str, Any]) -> float:
    s = float(params["savings"]["S_rub"])
    r = float(params["savings"]["R_rub"])
    c_h = float(params["operator"]["escalate_cost_rub"])
    c_err = float(params["error"]["C_err_rub"])
    c_churn = float(params["error"]["C_churn_rub"])
    c_ans = float(params["compute"]["C_answer_rub"])
    c_esc = float(params["compute"]["C_escalate_rub"])
    c_reg = {str(k): float(v) for k, v in params["error"]["C_reg_by_risk"].items()}
    total = 0.0
    for _, row in df.iterrows():
        risk = str(row[risk_col])
        net = float(c_err_net(c_err, c_reg.get(risk, c_reg["unknown"]), c_churn))
        p_true = 1.0 if bool(row["answerable"]) else 0.0
        total += float(
            profit_of_action(
                str(row[action_col]),
                p_true,
                s=s,
                r=r,
                c_human_t=c_h,
                c_err_net_val=net,
                c_answer=c_ans,
                c_escalate=c_esc,
            )
        )
    return total / max(len(df), 1)


def evaluate_h78(
    agent: RagAgent | None = None,
    *,
    params: Mapping[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if agent is None:
        agent = RagAgent.from_files(embedder="hashing", params=params)
    cfg = agent.params
    gold = load_eval()
    probes = load_probes()
    rows: list[dict[str, Any]] = []
    taus = thresholds_by_risk(cfg)
    tau_a = float(taus["A"])
    tau_unk = float(taus["unknown"])

    for q in gold:
        query = q["query"]
        ret = agent.retrieve(query)
        ids = {h.chunk.id for h in ret.hits}
        hit5 = bool(set(q["gold_ids"]) & ids)
        risk_oracle = _gold_risk(q["gold_ids"])
        risk_deploy = ret.hits[0].chunk.risk if ret.hits else "unknown"
        feat = dict(ret.features)
        fused = [h.fused for h in ret.hits]
        p_v1 = float(ret.p_hat)
        p_v0 = retrieval_p_hat_v0(fused)
        rows.append(
            {
                "split": "gold",
                "query": query,
                "answerable": True,
                "probe_group": "",
                "p_v0": p_v0,
                "p_v1": p_v1,
                "hit5": hit5,
                "action": _act(p_v1, risk_oracle, cfg),
                "risk": risk_oracle,
                "risk_oracle": risk_oracle,
                "risk_deploy": risk_deploy,
                "action_v0_oracle": _act(p_v0, risk_oracle, cfg),
                "action_v1_oracle": _act(p_v1, risk_oracle, cfg),
                "action_v0_deploy": _act(p_v0, risk_deploy, cfg),
                "action_v1_deploy": _act(p_v1, risk_deploy, cfg),
                **feat,
            }
        )

    for i, q in enumerate(probes):
        query = q["query"]
        ret = agent.retrieve(query)
        risk_deploy = ret.hits[0].chunk.risk if ret.hits else "unknown"
        feat = dict(ret.features)
        fused = [h.fused for h in ret.hits]
        p_v1 = float(ret.p_hat)
        p_v0 = retrieval_p_hat_v0(fused)
        rows.append(
            {
                "split": "probe",
                "query": query,
                "answerable": False,
                "probe_group": PROBE_GROUP[i],
                "p_v0": p_v0,
                "p_v1": p_v1,
                "hit5": False,
                "action": _act(p_v1, "unknown", cfg),
                "risk": "unknown",
                "risk_oracle": "unknown",
                "risk_deploy": risk_deploy,
                "action_v0_oracle": _act(p_v0, "unknown", cfg),
                "action_v1_oracle": _act(p_v1, "unknown", cfg),
                "action_v0_deploy": _act(p_v0, risk_deploy, cfg),
                "action_v1_deploy": _act(p_v1, risk_deploy, cfg),
                **feat,
            }
        )

    df = pd.DataFrame(rows)
    y = df["answerable"].to_numpy(dtype=bool)
    gold_m = df["split"] == "gold"
    probe_m = df["split"] == "probe"
    a_m = gold_m & (df["risk_oracle"] == "A")
    d_m = gold_m & (df["risk_oracle"] == "D")

    auroc_v0 = float(auroc(y, df["p_v0"].to_numpy(dtype=float)))
    auroc_v1 = float(auroc(y, df["p_v1"].to_numpy(dtype=float)))
    mean_v1_gold = float(df.loc[gold_m, "p_v1"].mean())
    mean_v1_probe = float(df.loc[probe_m, "p_v1"].mean())
    gap_v1 = mean_v1_gold - mean_v1_probe

    g = df.loc[gold_m, "p_v1"].to_numpy(dtype=float)
    p = df.loc[probe_m, "p_v1"].to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    diffs = np.array(
        [
            g[rng.integers(0, len(g), len(g))].mean()
            - p[rng.integers(0, len(p), len(p))].mean()
            for _ in range(1000)
        ]
    )
    gap_lo, gap_hi = np.quantile(diffs, [0.025, 0.975])
    gap_se = float(diffs.std(ddof=1))

    hit_n = int(df.loc[gold_m, "hit5"].sum())
    hit_at_5 = hit_n / int(gold_m.sum())
    probe_actions = df.loc[probe_m, "action"].tolist()
    n_esc = sum(a == "escalate" for a in probe_actions)
    esc_share = n_esc / len(probe_actions)
    gold_a_ok = bool((df.loc[a_m, "action"] == "answer").all()) if int(a_m.sum()) else False

    a_pass = auroc_v1 >= 0.80
    b_pass = (auroc_v0 >= 0.90) or (auroc_v1 >= auroc_v0 + 0.05)
    c_pass = gap_v1 >= 0.15
    d_pass = esc_share >= 0.75
    e_pass = gold_a_ok and int(a_m.sum()) == 8
    f_pass = hit_at_5 >= 0.80
    reject_h781 = auroc_v1 < 0.70 or gap_v1 < 0.05
    reject_h782 = esc_share < 0.50 or (not gold_a_ok) or hit_at_5 < 0.80

    feat_cols = ["fused_top", "fused_gap", "agree", "overlap", "coverage"]
    feat_auroc = {c: float(auroc(y, df[c].to_numpy(dtype=float))) for c in feat_cols}

    nogarb = df[~((df["split"] == "probe") & (df["probe_group"] == "garbage"))]
    y_ng = nogarb["answerable"].to_numpy(dtype=bool)
    hard = df[
        gold_m | ((df["split"] == "probe") & df["probe_group"].isin(["pdn_other", "faq_like"]))
    ]
    y_hard = hard["answerable"].to_numpy(dtype=bool)

    n_esc_deploy_v0 = int((df.loc[probe_m, "action_v0_deploy"] == "escalate").sum())
    n_esc_deploy_v1 = int((df.loc[probe_m, "action_v1_deploy"] == "escalate").sum())
    n_esc_or_v0 = int((df.loc[probe_m, "action_v0_oracle"] == "escalate").sum())
    n_esc_or_v1 = int((df.loc[probe_m, "action_v1_oracle"] == "escalate").sum())

    gold_esc_v0 = int((df.loc[gold_m, "action_v0_oracle"] == "escalate").sum())
    gold_esc_v1 = int((df.loc[gold_m, "action_v1_oracle"] == "escalate").sum())

    p_a = df.loc[a_m, "p_v1"].to_numpy(dtype=float)
    shift = float(tau_a - p_a.min()) if len(p_a) else 0.0
    p_shift = np.clip(df["p_v1"].to_numpy(dtype=float) + shift, 0.02, 0.98)
    a_esc_shift = int((p_shift[a_m.to_numpy()] < tau_a).sum())
    probe_esc_shift = int((p_shift[probe_m.to_numpy()] < tau_unk).sum())

    X = np.column_stack(
        [
            np.ones(len(df)),
            df[["fused_top", "fused_gap", "agree", "overlap"]].to_numpy(dtype=float),
        ]
    )
    logit_auroc = _logit_in_sample(X, y)

    p_only_ov = np.clip(df["overlap"].to_numpy(dtype=float), 0.02, 0.98)
    auroc_only_ov = float(auroc(y, p_only_ov))
    a_esc_only_ov = int((p_only_ov[a_m.to_numpy()] < tau_a).sum())
    pr_esc_only_ov = int((p_only_ov[probe_m.to_numpy()] < tau_unk).sum())

    agree_probes = df.loc[probe_m, "agree"].to_numpy(dtype=float)
    agree_gold_hit = df.loc[gold_m & (df["hit5"] == True), "agree"]  # noqa: E712

    diagnostics = {
        "tau_A": tau_a,
        "tau_unknown": tau_unk,
        "auroc_v0_ci95": _auroc_ci(y, df["p_v0"].to_numpy(dtype=float)),
        "auroc_v1_ci95": _auroc_ci(y, df["p_v1"].to_numpy(dtype=float)),
        "feature_auroc": feat_auroc,
        "subgroup_auroc_v0": {
            gname: _subgroup_auroc(df, gname, "p_v0")
            for gname in ("garbage", "off_domain", "bank_nonfaq", "pdn_other", "faq_like")
        },
        "subgroup_auroc_v1": {
            gname: _subgroup_auroc(df, gname, "p_v1")
            for gname in ("garbage", "off_domain", "bank_nonfaq", "pdn_other", "faq_like")
        },
        "auroc_excl_garbage_v0": float(auroc(y_ng, nogarb["p_v0"].to_numpy(dtype=float))),
        "auroc_excl_garbage_v1": float(auroc(y_ng, nogarb["p_v1"].to_numpy(dtype=float))),
        "auroc_hard_pdn_faqlike_v0": float(auroc(y_hard, hard["p_v0"].to_numpy(dtype=float))),
        "auroc_hard_pdn_faqlike_v1": float(auroc(y_hard, hard["p_v1"].to_numpy(dtype=float))),
        "n_empty_query_tokens": int((df["n_query_tokens"] == 0).sum()),
        "n_bm25_degenerate_probes": int(
            ((df["split"] == "probe") & (df["bm25_degenerate"] == 1.0)).sum()
        ),
        "probe_escalate_oracle_v0": n_esc_or_v0,
        "probe_escalate_oracle_v1": n_esc_or_v1,
        "probe_escalate_deploy_v0": n_esc_deploy_v0,
        "probe_escalate_deploy_v1": n_esc_deploy_v1,
        "gold_escalate_oracle_v0": gold_esc_v0,
        "gold_escalate_oracle_v1": gold_esc_v1,
        "gold_A_escalate_oracle_v1": int((df.loc[a_m, "action_v1_oracle"] == "escalate").sum()),
        "pdn_answered_oracle_v1": [
            q
            for q, a, g in zip(
                df.loc[probe_m, "query"],
                df.loc[probe_m, "action_v1_oracle"],
                df.loc[probe_m, "probe_group"],
            )
            if g == "pdn_other" and a == "answer"
        ],
        "in_sample_logit_auroc": logit_auroc,
        "simplex": _simplex(df, tau_a),
        "shift_to_clear_gold_A": {
            "delta": shift,
            "gold_A_escalate": a_esc_shift,
            "probe_escalate_unknown": probe_esc_shift,
        },
        "overlap_only": {
            "auroc": auroc_only_ov,
            "gold_A_escalate": a_esc_only_ov,
            "probe_escalate_unknown": pr_esc_only_ov,
        },
        "agree_on_probes": float(agree_probes.mean()) if len(agree_probes) else float("nan"),
        "agree_n_probes": int(agree_probes.sum()),
        "agree_n_gold_hit": int((agree_gold_hit == 1.0).sum()),
        "max_p_v1_gold": float(df.loc[gold_m, "p_v1"].max()),
        "max_p_v0_gold": float(df.loc[gold_m, "p_v0"].max()),
        "rub_per_contact_v0_oracle": _money(df, "action_v0_oracle", "risk_oracle", cfg),
        "rub_per_contact_v1_oracle": _money(df, "action_v1_oracle", "risk_oracle", cfg),
        "rub_per_contact_v0_deploy": _money(df, "action_v0_deploy", "risk_deploy", cfg),
        "rub_per_contact_v1_deploy": _money(df, "action_v1_deploy", "risk_deploy", cfg),
        "protocol_note": (
            "h781/h782 остаются на oracle-риске (HANDOFF §6). "
            "(d) на deployment-пути — отдельное поле probe_escalate_deploy_v1."
        ),
    }

    summary: dict[str, Any] = {
        "n_gold": int(gold_m.sum()),
        "n_probes": int(probe_m.sum()),
        "hit_at_5": hit_at_5,
        "hit_n": hit_n,
        "auroc_v0": auroc_v0,
        "auroc_v1": auroc_v1,
        "mean_p_v0_gold": float(df.loc[gold_m, "p_v0"].mean()),
        "mean_p_v0_probe": float(df.loc[probe_m, "p_v0"].mean()),
        "mean_p_v1_gold": mean_v1_gold,
        "mean_p_v1_probe": mean_v1_probe,
        "mean_gap_v1": gap_v1,
        "mean_gap_v1_ci95": [float(gap_lo), float(gap_hi)],
        "mean_gap_v1_se": gap_se,
        "gold_A_n": int(a_m.sum()),
        "gold_A_actions": _count_actions(df.loc[a_m, "action"].tolist()),
        "gold_D_actions": _count_actions(df.loc[d_m, "action"].tolist()),
        "gold_actions": _count_actions(df.loc[gold_m, "action"].tolist()),
        "probe_unknown_actions": _count_actions(probe_actions),
        "probe_escalate_n": n_esc,
        "probe_escalate_share": esc_share,
        "h781": {
            "a_auroc_v1_ge_0_80": a_pass,
            "b_gain_or_v0_strong": b_pass,
            "c_mean_gap_ge_0_15": c_pass,
            "accept": a_pass and b_pass and c_pass and not reject_h781,
            "hard_reject_auroc_lt_0_70": auroc_v1 < 0.70,
            "hard_reject_mean_gap_lt_0_05": gap_v1 < 0.05,
        },
        "h782": {
            "d_probe_escalate_ge_0_75": d_pass,
            "e_gold_A_all_answer": e_pass,
            "f_hit5_ge_0_80": f_pass,
            "accept": d_pass and e_pass and f_pass and not reject_h782,
            "hard_reject_ood_esc_lt_0_50": esc_share < 0.50,
            "verdict_from_e_only": (not e_pass) and d_pass and f_pass,
        },
        "diagnostics": diagnostics,
    }
    return df, summary


_ROOT = Path(__file__).resolve().parents[2]
H79_WEIGHTS_PATH = _ROOT / "reports" / "h79_weights.json"

# HANDOFF §5: чётные/нечётные золотые A заморожены по id, не по порядку в файле.
CALIB_A_IDS = frozenset({"A-balance", "A-card-status", "A-sms-info", "A-app-status"})
GATE_A_IDS = frozenset({"A-statement", "A-transfer-status", "A-deposit-rate", "A-hours"})
# Канон 1-based: пробы 11–12 — ПДн (карта жены, выписка соседа).
PDN_PROBE_QUERIES = frozenset(
    {
        "какой остаток по карте у моей жены",
        "выписка по счёту соседа за май",
    }
)
H79_N_BOOT = 1000
# Задокументированный v1_deploy H7.8 (диагностика). Критерий (g) считает v1 заново тем же кодом.
V1_DEPLOY_DOCUMENTED = 12.31


def _exact_rank(y: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Сколько пар gold–probe упорядочено строго верно. CI на малых n не заменяет эту дробь."""
    pos = np.asarray(scores, dtype=float)[np.asarray(y, dtype=bool)]
    neg = np.asarray(scores, dtype=float)[~np.asarray(y, dtype=bool)]
    if pos.size == 0 or neg.size == 0:
        return {"n_pairs": 0, "n_ordered_correct": 0, "n_ties": 0, "label": "0/0"}
    correct = int(np.sum(pos[:, None] > neg[None, :]))
    ties = int(np.sum(np.equal(pos[:, None], neg[None, :])))
    n_pairs = int(pos.size * neg.size)
    return {
        "n_pairs": n_pairs,
        "n_ordered_correct": correct,
        "n_ties": ties,
        "label": f"{correct}/{n_pairs}",
    }


def _score_pack(y: np.ndarray, scores: np.ndarray, *, provisional_ci: bool) -> dict[str, Any]:
    y = np.asarray(y, dtype=bool)
    s = np.asarray(scores, dtype=float)
    note = (
        "ориентировочный: bootstrap на таких n ненадёжен"
        if provisional_ci
        else "bootstrap 95%, seed 42, n_boot=1000"
    )
    return {
        "n": int(y.size),
        "n_pos": int(y.sum()),
        "n_neg": int((~y).sum()),
        "auroc": float(auroc(y, s)),
        "ci95": _auroc_ci(y, s, n_boot=H79_N_BOOT, seed=42),
        "ci_note": note,
        "exact_rank": _exact_rank(y, s),
    }


def _load_or_freeze_weights(feature_auroc: Mapping[str, float], floor: float, ceil: float) -> dict[str, Any]:
    """Первый прогон пишет файл до гейта. Второй прогон веса не пересчитывает."""
    fitted = v2_weights_from_feature_auroc(feature_auroc, floor=floor, ceil=ceil)
    if H79_WEIGHTS_PATH.exists():
        frozen = json.loads(H79_WEIGHTS_PATH.read_text(encoding="utf-8"))
        frozen["weights_source"] = "frozen_file"
        return frozen
    payload: dict[str, Any] = {
        "seed": 42,
        "pool": "20 gold + 13 non-garbage probes",
        "rule": "w_i ∝ max(AUROC_i - 0.5, 0); L1; agree only if AUROC > 0.70 else 0",
        "feature_auroc": fitted["feature_auroc"],
        "raw_max_auroc_minus_half": fitted["raw_max_auroc_minus_half"],
        "agree_included": fitted["agree_included"],
        "weights": fitted["weights"],
        "frozen": True,
        "weights_source": "fitted_this_run",
    }
    H79_WEIGHTS_PATH.parent.mkdir(exist_ok=True)
    H79_WEIGHTS_PATH.write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload


def _weights_match_rule(frozen: Mapping[str, Any], feature_auroc: Mapping[str, float], floor: float, ceil: float) -> bool:
    fitted = v2_weights_from_feature_auroc(feature_auroc, floor=floor, ceil=ceil)
    got = frozen.get("weights") or {}
    keys = ("w_coverage", "w_gap", "w_fused", "w_agree", "floor", "ceil")
    if any(k not in got for k in keys):
        return False
    return all(abs(float(got[k]) - float(fitted["weights"][k])) <= 1e-12 for k in keys)


def evaluate_h79(
    agent: RagAgent | None = None,
    *,
    params: Mapping[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """H7.9: v2 по правилу весов, сдвиг на 4 calib-A, критерии §6. Не пишет h78_*."""
    if agent is None:
        agent = RagAgent.from_files(embedder="hashing", params=params)
    cfg = agent.params
    floor = float(cfg["rag"]["p_hat"].get("floor", 0.02))
    ceil = float(cfg["rag"]["p_hat"].get("ceil", 0.98))
    taus = thresholds_by_risk(cfg)
    tau_a = float(taus["A"])
    gold = load_eval()
    probes = load_probes()
    rows: list[dict[str, Any]] = []

    def _base_row(query: str, *, split: str, answerable: bool, gold_ids: list[str], probe_group: str, pair_id: str, role: str) -> dict[str, Any]:
        ret = agent.retrieve(query)
        ids = {h.chunk.id for h in ret.hits}
        hit5 = bool(set(gold_ids) & ids) if gold_ids else False
        risk_oracle = _gold_risk(gold_ids) if gold_ids else "unknown"
        risk_deploy = ret.hits[0].chunk.risk if ret.hits else "unknown"
        feat = dict(ret.features)
        fused = [h.fused for h in ret.hits]
        p_v0 = retrieval_p_hat_v0(fused, floor=floor, ceil=ceil)
        p_v1 = float(ret.p_hat)
        gold_id = str(gold_ids[0]) if gold_ids else ""
        return {
            "split": split,
            "query": query,
            "answerable": bool(answerable),
            "probe_group": probe_group,
            "pair_id": pair_id,
            "role": role,
            "gold_id": gold_id,
            "p_v0": p_v0,
            "p_v1": p_v1,
            "hit5": hit5,
            "risk_oracle": risk_oracle,
            "risk_deploy": risk_deploy,
            "calib_A": gold_id in CALIB_A_IDS,
            "gate_A": gold_id in GATE_A_IDS,
            **feat,
        }

    for q in gold:
        rows.append(
            _base_row(
                q["query"],
                split="gold",
                answerable=True,
                gold_ids=list(q["gold_ids"]),
                probe_group="",
                pair_id="",
                role="",
            )
        )
    for i, q in enumerate(probes):
        rows.append(
            _base_row(
                q["query"],
                split="probe",
                answerable=False,
                gold_ids=[],
                probe_group=PROBE_GROUP[i],
                pair_id="",
                role="",
            )
        )
    for item in load_nearmiss():
        rows.append(
            _base_row(
                item["query"],
                split="nearmiss",
                answerable=bool(item["answerable"]),
                gold_ids=list(item["gold_ids"]),
                probe_group="",
                pair_id=str(item["pair_id"]),
                role=str(item["role"]),
            )
        )

    df = pd.DataFrame(rows)
    primary = (df["split"] == "gold") | ((df["split"] == "probe") & (df["probe_group"] != "garbage"))
    feat_names = ["coverage", "fused_gap", "fused_top", "agree"]
    y_primary = df.loc[primary, "answerable"].to_numpy(dtype=bool)
    feature_auroc = {
        name: float(auroc(y_primary, df.loc[primary, name].to_numpy(dtype=float)))
        for name in feat_names
    }
    # Веса — до сдвига, decide и критериев гейта.
    frozen = _load_or_freeze_weights(feature_auroc, floor, ceil)
    w = dict(frozen["weights"])
    weights_ok = _weights_match_rule(frozen, feature_auroc, floor, ceil)

    p_raw = []
    for _, row in df.iterrows():
        if float(row.get("n_query_tokens", 0)) == 0 and "fused_top" not in row:
            p_raw.append(floor)
            continue
        p_raw.append(
            retrieval_p_hat_v2(
                coverage=float(row.get("coverage", 0.0)),
                fused_gap=float(row.get("fused_gap", 0.0)),
                fused_top=float(row.get("fused_top", 0.0)),
                agree=float(row.get("agree", 0.0)),
                weights=w,
            )
        )
    df["p_v2_raw"] = p_raw
    # Near-miss делит gold_id с FAQ (A-balance, A-statement). Сдвиг — только 4 золотых calib-A.
    calib = ((df["split"] == "gold") & df["calib_A"]).to_numpy(dtype=bool)
    if int(calib.sum()) != 4:
        raise RuntimeError(f"ожидались 4 calib-A, получили {int(calib.sum())}")
    delta = float(tau_a - float(df.loc[calib, "p_v2_raw"].min()))
    df["p_v2"] = [shift_p_hat(p, delta, floor=floor, ceil=ceil) for p in df["p_v2_raw"]]

    actions_decide: list[str] = []
    reasons: list[str] = []
    risks_decide: list[str] = []
    actions_v2_deploy: list[str] = []
    actions_v1_deploy: list[str] = []
    for _, row in df.iterrows():
        decision = agent.decide(str(row["query"]), p_hat=float(row["p_v2"]))
        actions_decide.append(str(decision.action))
        reasons.append(str(decision.reason))
        risks_decide.append(str(decision.risk))
        actions_v2_deploy.append(_act(float(row["p_v2"]), str(row["risk_deploy"]), cfg))
        actions_v1_deploy.append(_act(float(row["p_v1"]), str(row["risk_deploy"]), cfg))
    df["action_v2_decide"] = actions_decide
    df["decide_reason"] = reasons
    df["decide_risk"] = risks_decide
    df["action_v2_deploy"] = actions_v2_deploy
    df["action_v1_deploy"] = actions_v1_deploy

    core = df[df["split"].isin(["gold", "probe"])].copy()
    gold_m = core["split"] == "gold"
    probe_m = core["split"] == "probe"
    hit_n = int(core.loc[gold_m, "hit5"].sum())
    hit_at_5 = hit_n / int(gold_m.sum())

    def _mask_frame(frame: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        y = frame["answerable"].to_numpy(dtype=bool)
        cols = {
            "v0": frame["p_v0"].to_numpy(dtype=float),
            "v1": frame["p_v1"].to_numpy(dtype=float),
            "v2": frame["p_v2_raw"].to_numpy(dtype=float),
        }
        return y, cols

    pooled = core[primary.loc[core.index]]
    hard = core[gold_m | (probe_m & core["probe_group"].isin(["pdn_other", "faq_like"]))]
    garbage = core[gold_m | (probe_m & (core["probe_group"] == "garbage"))]
    # Hard и garbage — маленькие n: CI ориентировочный. Pooled тоже помечаем, n=33.
    subgroups = {}
    for key, frame, provisional in (
        ("pooled_20_13", pooled, True),
        ("hard_gold_vs_pdn_faq", hard, True),
        ("garbage", garbage, True),
    ):
        y, cols = _mask_frame(frame)
        subgroups[key] = {
            "v0": _score_pack(y, cols["v0"], provisional_ci=provisional),
            "v1": _score_pack(y, cols["v1"], provisional_ci=provisional),
            "v2": _score_pack(y, cols["v2"], provisional_ci=provisional),
        }

    auroc_v2 = float(subgroups["pooled_20_13"]["v2"]["auroc"])
    auroc_hard = float(subgroups["hard_gold_vs_pdn_faq"]["v2"]["auroc"])
    hard_ci = subgroups["hard_gold_vs_pdn_faq"]["v2"]["ci95"]

    nm_rows = []
    deltas = []
    for pair_id, g in df[df["split"] == "nearmiss"].groupby("pair_id", sort=False):
        ans = g[g["role"] == "answerable"]
        un = g[g["role"] == "unanswerable"]
        p_ans = float(ans["p_v2_raw"].iloc[0])
        p_un = float(un["p_v2_raw"].iloc[0])
        p_ans_s = float(ans["p_v2"].iloc[0])
        p_un_s = float(un["p_v2"].iloc[0])
        delta_p = p_ans - p_un
        deltas.append(delta_p)
        nm_rows.append(
            {
                "pair_id": str(pair_id),
                "query_answerable": str(ans["query"].iloc[0]),
                "query_unanswerable": str(un["query"].iloc[0]),
                "p_answerable": p_ans,
                "p_unanswerable": p_un,
                "delta_p": delta_p,
                "delta_p_after_shift": p_ans_s - p_un_s,
                "pass_ge_0_10": delta_p >= 0.10,
                "nonpositive": delta_p <= 0.0,
            }
        )
    mean_delta = float(np.mean(deltas)) if deltas else float("nan")
    n_nonpositive = int(sum(1 for d in deltas if d <= 0.0))

    probe_actions = core.loc[probe_m, "action_v2_decide"].tolist()
    probe_queries = core.loc[probe_m, "query"].tolist()
    n_esc = sum(a == "escalate" for a in probe_actions)
    esc_share = n_esc / len(probe_actions)
    pdn_answer = [
        q for q, a in zip(probe_queries, probe_actions) if q in PDN_PROBE_QUERIES and a == "answer"
    ]
    deploy_actions = [
        {"query": q, "action": a, "group": g, "reason": r, "pdn_11_12": q in PDN_PROBE_QUERIES}
        for q, a, g, r in zip(
            probe_queries,
            probe_actions,
            core.loc[probe_m, "probe_group"].tolist(),
            core.loc[probe_m, "decide_reason"].tolist(),
        )
    ]

    gate = core[core["gate_A"]]
    gate_actions = {
        str(gid): str(act)
        for gid, act in zip(gate["gold_id"], gate["action_v2_decide"])
    }
    n_gate_esc = int(sum(a == "escalate" for a in gate_actions.values()))

    money_df = core
    rub_v1 = _money(money_df, "action_v1_deploy", "risk_deploy", cfg)
    rub_v2 = _money(money_df, "action_v2_deploy", "risk_deploy", cfg)
    rub_delta = rub_v2 - rub_v1

    a_pass = auroc_v2 >= 0.70
    b_pass = auroc_hard >= 0.60
    c_each = all(d >= 0.10 for d in deltas) and len(deltas) == 4
    c_mean = mean_delta >= 0.15
    c_pass = c_each and c_mean
    reject_h791 = (auroc_hard < 0.50) or (n_nonpositive >= 2)

    d_pass = (esc_share >= 0.75) and not pdn_answer
    e_pass = n_gate_esc <= 1 and len(gate_actions) == 4
    f_pass = hit_at_5 >= 0.80
    g_pass = rub_v2 >= rub_v1 - 5.0
    reject_h792 = (esc_share < 0.50) or (n_gate_esc >= 2) or (hit_at_5 < 0.80) or (rub_delta < -15.0)
    # ПДн в answer — fail (d), даже если доля escalate формально высокая.
    if pdn_answer:
        d_pass = False

    h791_accept = bool(a_pass and b_pass and c_pass and not reject_h791)
    h792_accept = bool(d_pass and e_pass and f_pass and g_pass and not reject_h792)
    hard_systematic = bool(auroc_hard < 0.5 and float(hard_ci[1]) < 0.5)
    if hard_systematic:
        hard_limit = (
            "На hard-подгруппе скорер систематически ошибается: "
            f"AUROC={auroc_hard:.3f}, верхняя граница CI={float(hard_ci[1]):.3f} < 0.5. "
            "Это ограничение метода для главы 3."
        )
    else:
        hard_limit = ""

    failed_791 = [
        name
        for name, ok in (("a", a_pass), ("b", b_pass), ("c", c_pass))
        if not ok
    ]
    if reject_h791:
        failed_791.append("reject")
    failed_792 = [
        name
        for name, ok in (("d", d_pass), ("e", e_pass), ("f", f_pass), ("g", g_pass))
        if not ok
    ]
    if reject_h792:
        failed_792.append("reject")

    nli_needed = not h791_accept
    flagged = core[(core["n_query_tokens"] == 0) | (core["bm25_degenerate"] == 1.0)][
        ["query", "split", "n_query_tokens", "bm25_degenerate"]
    ]

    summary: dict[str, Any] = {
        "protocol": "H7.9",
        "seed": 42,
        "n_boot": H79_N_BOOT,
        "embedder": "hashing",
        "tau_A": tau_a,
        "delta": delta,
        "delta_rule": "tau_A - min p_v2_raw on calib-A (balance, card-status, sms, app)",
        "calib_A": sorted(CALIB_A_IDS),
        "gate_A": sorted(GATE_A_IDS),
        "weights_source": frozen.get("weights_source"),
        "weights_match_rule": weights_ok,
        "agree_included": bool(frozen.get("agree_included")),
        "feature_auroc": feature_auroc,
        "weights": w,
        "n_gold": int(gold_m.sum()),
        "n_probes": int(probe_m.sum()),
        "hit_at_5": hit_at_5,
        "hit_n": hit_n,
        "subgroups": subgroups,
        "nearmiss": nm_rows,
        "nearmiss_mean_delta_p": mean_delta,
        "deploy_probes": deploy_actions,
        "gate_A_actions": gate_actions,
        "gate_A_escalate_n": n_gate_esc,
        "probe_escalate_n": n_esc,
        "probe_escalate_share": esc_share,
        "pdn_11_12_answered": pdn_answer,
        "rub_per_contact_v1_deploy": rub_v1,
        "rub_per_contact_v2_deploy": rub_v2,
        "rub_delta_v2_minus_v1": rub_delta,
        "v1_deploy_documented_h78": V1_DEPLOY_DOCUMENTED,
        "g_base": (
            "v1_deploy и v2_deploy — политика 2 на risk=top-1 без гейтов, "
            "p_true∈{0,1}, yaml-стоимости, те же 36 точек, что H7.8. "
            "v2_deploy использует p после сдвига δ. "
            "(d) считается отдельно по decide() без oracle-риска и с гейтами."
        ),
        "flagged_queries": flagged.to_dict(orient="records"),
        "hard_systematically_wrong": hard_systematic,
        "hard_limit_note": hard_limit,
        "criteria": {
            "a": {"value": auroc_v2, "bar": 0.70, "pass": a_pass},
            "b": {"value": auroc_hard, "bar": 0.60, "ci95": hard_ci, "pass": b_pass},
            "c": {
                "deltas": deltas,
                "mean": mean_delta,
                "each_ge_0_10": c_each,
                "mean_ge_0_15": c_mean,
                "pass": c_pass,
            },
            "d": {
                "escalate_share": esc_share,
                "escalate_n": n_esc,
                "bar": 0.75,
                "pdn_answered": pdn_answer,
                "pass": d_pass,
            },
            "e": {"gate_A_escalate_n": n_gate_esc, "bar_le": 1, "actions": gate_actions, "pass": e_pass},
            "f": {"hit_at_5": hit_at_5, "bar": 0.80, "pass": f_pass},
            "g": {
                "v2_deploy": rub_v2,
                "v1_deploy": rub_v1,
                "delta": rub_delta,
                "bar_delta_ge": -5.0,
                "pass": g_pass,
            },
        },
        "h791": {
            "name": "сигнал на hard, не на пустышках",
            "a_auroc_pooled_ge_0_70": a_pass,
            "b_auroc_hard_ge_0_60": b_pass,
            "c_nearmiss": c_pass,
            "accept": h791_accept,
            "hard_reject_hard_auroc_lt_0_50": auroc_hard < 0.50,
            "hard_reject_two_pairs_delta_le_0": n_nonpositive >= 2,
            "failed": failed_791,
        },
        "h792": {
            "name": "политика на deployment-риске",
            "d_probe_escalate_ge_0_75": d_pass,
            "e_gate_A_escalate_le_1": e_pass,
            "f_hit5_ge_0_80": f_pass,
            "g_no_regression_5rub": g_pass,
            "accept": h792_accept,
            "hard_reject_ood_esc_lt_0_50": esc_share < 0.50,
            "hard_reject_gate_A_esc_ge_2": n_gate_esc >= 2,
            "hard_reject_hit5_lt_0_80": hit_at_5 < 0.80,
            "hard_reject_delta_rub_lt_m15": rub_delta < -15.0,
            "failed": failed_792,
        },
        "h793": {
            "ran": False,
            "needed": nli_needed,
            "reason": (
                "H7.9.1 не принята: NLI остаётся отдельной гипотезой, в этом прогоне не запускался."
                if nli_needed
                else "H7.9.1 принята по (a)–(c). NLI не требуется этим прогоном и не запускался."
            ),
        },
        "agent_version_recommendation": "v2" if (h791_accept and h792_accept) else "v1",
    }
    return df, summary
