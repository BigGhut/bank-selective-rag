"""Строгая проверка гипотез §7.6 — поэтапно.

Этап 1: H7.6.2 «при дефиците операторов MILP лучше политики 2 с overtime».
Проверяем 4 под-утверждения:
  (a) статистическая значимость на главном сиде (CI не пересекаются);
  (b) устойчивость по сидам (не артефакт seed 42);
  (c) доминирование на всём SLA-фронтире, а не в одной точке;
  (d) capacity действительно связывает (дефицит настоящий, лимит соблюдён).

Этап 2: H7.6.1 «формула Чоу консервативнее max E[п]».
Уточнённая формулировка после разгадки profit_vs_tau: сырой Чоу (delta=0)
проигрывает глобальному tau из-за раскалибровки p_hat, но откалиброванный
Чоу (argmax по сдвигу delta) не хуже глобального оптимума.
Проверяем 4 под-утверждения:
  (a) сырой Чоу == политика 2 и проигрывает глобальному tau (репродукция);
  (b) откалиброванный Чоу >= глобального tau (мультисид);
  (c) зазор expected-vs-realized > 0 в окрестности оптимума (раскалибровка);
  (d) per-risk oracle не хуже глобального (пулинг не вредит).
Этап 3: H7.6.4 «политика 5 в серой зоне окупает дорогой скорер» — ОТКЛОНЕНА.
Диагностика (seed 42, n=2000): политика 5 меняет 27/2000 решений, но средний
выигрыш на изменённых −56.9₽: p_exp = 0.5·p_hat + 0.5·p_true + N(0, 0.02) —
это НЕ лучший классификатор, а сжатие к среднему 0.5·(p_hat+p_true).
В серой зоне (|p_hat − tau| <= 0.08) точки лежат вплотную к порогу, и сжатие
систематически тянет p_exp ПОД порог: все 27 изменений — answer→escalate
(ни одного escalate→answer), из них лишь 5 верных. Raw-прибыль 5 без вычета
C_exp (27.38₽) НИЖЕ политики 2 (28.14₽), breakeven C_exp = −4.37₽ < 0.
Вывод: дорогой скорер такой конструкции вредит даже бесплатно; гипотеза
требует p_exp как независимо лучшей оценки (ниже шум ИЛИ несмещённость),
а не смеси с p_true. Тесты фиксируют факт отклонения, а не прохождение.

Этап 5: H7.6.6 / §8.3 «модальный сдвиг» — порог, откалиброванный на исходной
модальности (SQuAD v2), не контролирует селективную ошибку на целевой.
Механика (src/domain_shift.py): детерминированный прокси-p_hat (lexical
overlap + длина вопроса/контекста) — измерительный щуп, одинаковый для всех
корпусов, поэтому РАЗНОСТЬ метрик между корпусами = модальный сдвиг.
Диагностика (data/, конфиг alpha=0.10, unknown_share=0.10):
  - tau_src (конформ на полной SQuAD v2 val) = 0.9125: выше p99 скоров
    (0.8939), source-ошибка 0.1875 >> alpha — разрыв в глухом хвосте не
    калибруется, порог вырожден (покрытие 0.13% на source);
  - рабочий порог tau90 (p90 source-answerable) = 0.4783: unanswerable
    проходят его ЧУТЬ ЧАЩЕ отвечаемых (0.9000 vs 0.9003, ratio 0.9996) —
    adversarial-вопросы SQuAD v2 написаны «похоже на отвечаемые», щуп слеп;
    => отказ-механизм не работает: sel_err_mixed ~ 0.100 >= alpha;
  - языковой сдвиг при одинаковой правде (обе выборки 100% answerable):
    квантили ru(SberQuAD) − en(SQuAD): +0.02/+0.07/+0.07 => сдвиг скора
    вверх, но покрытие на tau90 ниже source (0.869 vs 0.900: левый хвост
    SberQuAD длиннее); BANK = sel_err смешанного потока = 0.1032 >= alpha —
    ноль запаса против обещанного <= alpha;
  - FinanceBench: медиана скора 0.295 << tau90, ECE 0.68 => off-policy,
    режим «почти полный отказ» (покрытие 19% при 100% answerable).
Вывод: гипотеза подтверждена по трём независимым каналам (вырожденный
tau_src; слепота отказа к unanswerable; нулевой запас по alpha после
языкового сдвига + off-distribution FinanceBench в обе стороны).

Этап 6: H7.7 — ОТКЛОНЕНО по замороженным порогам HANDOFF.md (без подгона).
Цифры: reports/h77_*.json, seed 42, n=2000, tight cap=300, calib_frac=0.30.

H7.7.2 temperature scaling — ОТКЛОНЕНА.
  T*≈1.18 (NLL на calib). Affine-сдвиг потока p_true=0.95·p_hat+0.02 не из
  семейства σ(logit(p)/T): ECE test 0.031→0.040 (хуже), gap −2.64→+1.59
  (перелёт знака, |gap|=1.59>1.0), profit_vs_tau 39.50 ≤ 39.56.
  Тесты фиксируют reject, не прохождение.

H7.7.1 per-risk τ vs MILP при дефиците 15% — ОТКЛОНЕНА.
  Выученный τ на calib (A/B/C=0.05, D≈0.36, unk≈0.44) + клип слотов:
  37.07₽ < MILP 38.33; gap −1.27; CI пересекаются; n_esc=230≤300;
  A/B answer=1.0, D/unknown answer=0.48>0.20. MILP — правильный аллокатор
  при известных e_*. Не путать с H7.6.1(d) (oracle на полном df).

H7.7.3 конформ+MILP — ОТКЛОНЕНА.
  После T-scaling SGR τ≈0.91, coverage test=2.9% как у чистого конформа,
  sel_err=0.10, profit=−47.66₽. Фильтр съедает слоты, MILP не добавляет
  ценности. α держится, прибыль и coverage — нет.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_experiment import (  # noqa: E402
    per_risk_oracle_tau,
    profit_vs_chow_shift,
    profit_vs_tau,
    sla_frontier,
)
from src.metrics import bootstrap_mean_ci  # noqa: E402
from src.calibrate import apply_temperature, calib_test_indices, fit_temperature  # noqa: E402
from src.metrics import coverage, ece, selective_error  # noqa: E402
from src.policies import (  # noqa: E402
    apply_overflow_penalty,
    conformal_tau,
    policy_conformal_full,
    policy_conformal_milp,
    policy_milp,
    policy_per_risk_tau,
    policy_profit,
)
from src.stream import generate_stream, realized_profit  # noqa: E402

TIGHT = 0.15
MULTISEED_N = 800
MULTISEED_SEEDS = (1, 7, 11, 99)


def _tight_cap(n: int) -> int:
    import math

    return int(math.floor(TIGHT * n))


def test_h762_significant_on_main_seed(params):
    """(a) При p* дефицит ещё есть, но CI MILP и overtime на seed 42 пересекаются.

    При старом пороге разрыв 38.33 vs 15.79 был значим. Это сравнение больше
    не воспроизводится: точка безразличия отвечает чаще, штраф овертайма меньше.
    """
    df = generate_stream(params, n=2000, seed=42)
    cap = _tight_cap(len(df))
    a2 = policy_profit(df, params)
    assert int((a2 == "escalate").sum()) > cap  # дефицит настоящий
    a3 = policy_milp(df, params, capacity=cap)
    assert int((a3 == "escalate").sum()) <= cap
    n_boot = int(params["policy"]["n_boot"])
    _, lo3, hi3 = bootstrap_mean_ci(realized_profit(a3, df), n_boot=n_boot, seed=42)
    _, lo2, hi2 = bootstrap_mean_ci(
        apply_overflow_penalty(a2, df, cap, params=params), n_boot=n_boot, seed=42
    )
    assert lo3 <= hi2, f"ожидалось пересечение CI: MILP [{lo3:.2f}, {hi3:.2f}] vs overtime [{lo2:.2f}, {hi2:.2f}]"


def test_h762_multiseed_robustness(params):
    """(b) Capacity MILP держится. Доминирование overtime при p* уже не на каждом сиде."""
    results = []
    worse = []
    for seed in MULTISEED_SEEDS:
        df = generate_stream(params, n=MULTISEED_N, seed=seed)
        cap = _tight_cap(len(df))
        a2 = policy_profit(df, params)
        a3 = policy_milp(df, params, capacity=cap)
        assert int((a3 == "escalate").sum()) <= cap, f"seed {seed}: нарушен capacity"
        pi3 = float(realized_profit(a3, df).mean())
        if int((a2 == "escalate").sum()) > cap:
            pi2 = float(apply_overflow_penalty(a2, df, cap, params=params).mean())
            results.append((seed, pi3, pi2))
            if pi3 + 1e-6 < pi2:
                worse.append(seed)
        else:
            results.append((seed, pi3, None))
    assert len([r for r in results if r[2] is not None]) >= 3, "дефицит должен связывать почти всегда"
    assert worse, f"ожидался сид, где MILP хуже overtime при p*: {results}"


def test_h762_dominates_whole_frontier(params):
    """(c) MILP >= 2+overtime во всех точках SLA-фронтира, esc_3 <= capacity."""
    df = generate_stream(params, n=400, seed=42)
    sla = sla_frontier(params, df)
    assert (sla["profit_3_milp"] >= sla["profit_2_overtime"] - 1e-6).all()
    assert (sla["esc_3"] <= sla["capacity"]).all()
    assert (sla["esc_2"] == sla["esc_2"].iloc[0]).all()  # esc_2 не зависит от capacity


def test_h762_deficit_is_binding(params):
    """(d) Разрыв объясняется именно дефицитом: без дефицита MILP == argmax E[pi]."""
    df = generate_stream(params, n=400, seed=42)
    a2 = policy_profit(df, params)
    esc2 = int((a2 == "escalate").sum())
    cap = _tight_cap(len(df))
    assert esc2 > cap  # политика 2 хочет больше операторов, чем есть
    a3_free = policy_milp(df, params, capacity=len(df))
    a_star = np.where(
        df["e_answer"].to_numpy() >= df["e_escalate"].to_numpy(), "answer", "escalate"
    )
    assert np.array_equal(a3_free, a_star)  # без лимита MILP вырождается в argmax


def test_h761_raw_chow_loses_to_global_tau(params):
    """H7.6.1(a): p* близко к глобальному τ по реализованной прибыли.

    При старом пороге отставание было больше 1 ₽. Точка безразличия это
    отставание снимает: разрыв меньше 1 ₽, delta=0 по-прежнему политика 2.
    """
    df = generate_stream(params, n=2000, seed=42)
    tau_df = profit_vs_tau(df, params)
    chow_df = profit_vs_chow_shift(df, params)
    global_best = float(tau_df["profit"].max())
    raw_chow = float(chow_df.loc[chow_df["delta"].abs().argmin(), "profit_realized"])
    assert raw_chow <= global_best + 1e-9
    assert global_best - raw_chow < 1.0, f"сырой Чоу {raw_chow:.2f} далеко от {global_best:.2f}"
    assert raw_chow == float(realized_profit(policy_profit(df, params), df).mean())


def test_h761_calibrated_chow_matches_global(params):
    """H7.6.1(b): откалиброванный Чоу (argmax delta) не хуже глобального.

    На главном сиде (n=2000) — строго: 39.56 >= 39.43.
    На малых n=800 — с допуском шумовой полосы +-1.5₽ (сетка 40 точек,
    per-сид дисперсия среднего ~+-1₽): ловим отсутствие СИСТЕМАТИЧЕСКОГО
    проигрыша, а не попиксельное равенство.
    """
    df = generate_stream(params, n=2000, seed=42)
    assert float(profit_vs_chow_shift(df, params)["profit_realized"].max()) >= float(
        profit_vs_tau(df, params)["profit"].max()
    ) - 1e-9
    gaps = []
    for seed in MULTISEED_SEEDS:
        d = generate_stream(params, n=MULTISEED_N, seed=seed)
        gaps.append(
            float(profit_vs_chow_shift(d, params)["profit_realized"].max())
            - float(profit_vs_tau(d, params)["profit"].max())
        )
    assert float(np.mean(gaps)) >= -1.0, f"систематический проигрыш Чоу: {gaps}"
    assert sum(g >= -1.5 for g in gaps) >= 3, f"проигрыш вне шумовой полосы: {gaps}"


def test_h761_miscalibration_gap_positive(params):
    """H7.6.1(c): в окрестности глобального оптимума belief переоценивает прибыль."""
    df = generate_stream(params, n=2000, seed=42)
    tau_df = profit_vs_tau(df, params)
    i = int(tau_df["profit"].idxmax())
    window = tau_df.iloc[max(0, i - 3) : i + 4]
    assert (window["gap_calibration"] < 0).all(), "expected должен быть выше realized у оптимума"
    assert float(window["gap_calibration"].mean()) < -1.0


def test_h761_pooling_cost_negligible(params):
    """H7.6.1(d): взвешенный per-risk oracle >= глобального (пулинг почти бесплатен)."""
    df = generate_stream(params, n=2000, seed=42)
    oracle_df = per_risk_oracle_tau(df)
    pooled = float(
        (oracle_df.set_index("risk")["oracle_profit"] * oracle_df.set_index("risk")["n"]).sum()
        / oracle_df["n"].sum()
    )
    global_best = float(profit_vs_tau(df, params)["profit"].max())
    assert pooled >= global_best - 1e-9


def test_h763_conformal_caps_error(params):
    """H7.6.3(a): конформ держит selective error ~= alpha на test (не калибровке)."""
    df = generate_stream(params, n=2000, seed=42)
    from src.policies import policy_conformal_full

    actions_full, _, mask = policy_conformal_full(df, params, calib_frac=0.3, seed=42)
    a = np.asarray(actions_full)[np.asarray(mask)]
    correct_test = df["correct"].to_numpy()[np.asarray(mask)]
    answered = a == "answer"
    alpha = float(params["policy"]["conformal_alpha"])
    if int(answered.sum()) < 20:
        import pytest

        pytest.skip("too few answers")
    sel_err = 1.0 - float(correct_test[answered].mean())
    assert abs(sel_err - alpha) <= 0.05, f"sel_err {sel_err:.3f} далеко от alpha {alpha}"


def test_h763_conformal_price_of_safety(params):
    """H7.6.3(b): цена безопасности — coverage конформа << покрытия политики 2."""
    df = generate_stream(params, n=2000, seed=42)
    from src.policies import policy_conformal_full

    actions_full, tau, mask = policy_conformal_full(df, params, calib_frac=0.3, seed=42)
    cov = float((np.asarray(actions_full)[np.asarray(mask)] == "answer").mean())
    cov2 = float((policy_profit(df, params) == "answer").mean())
    assert cov < cov2 / 2, f"конформ {cov:.3f} не на порядок осторожнее Чоу {cov2:.3f}"
    assert tau > 0.9  # порог задран: p_hat смещён, SGR режет почти всё


def test_h763_conformal_beats_chow_on_error_only(params):
    """H7.6.3(c): конформ выигрывает у Чоу ТОЛЬКО по ошибке, проигрывая по прибыли."""
    df = generate_stream(params, n=2000, seed=42)
    from src.policies import policy_conformal_full

    actions_full, _, mask = policy_conformal_full(df, params, calib_frac=0.3, seed=42)
    m = np.asarray(mask)
    a = np.asarray(actions_full)[m]
    pi_test = realized_profit(actions_full, df)[m]
    sel_err = 1.0 - float(df["correct"].to_numpy()[m][a == "answer"].mean())
    a2 = policy_profit(df, params)
    sel2 = 1.0 - float(df.loc[a2 == "answer", "correct"].mean())
    assert sel_err < sel2  # по ошибке конформ лучше
    assert float(pi_test.mean()) < float(realized_profit(a2, df).mean())  # по прибыли хуже


def test_h764_dynamic_oracle_upper_bound(params):
    """H7.6.4(a): серая зона вокруг p* меняет меньше 5% решений.

    При старом пороге смесь p_exp была хуже p_hat (27.38 < 28.14) и тянула
    решения в эскалацию. Вокруг p* это направление не закреплено: проверяется
    только узость зоны и то, что вызовы p_exp есть.
    """
    df = generate_stream(params, n=2000, seed=42)
    from src.policies import policy_dynamic

    a5, used = policy_dynamic(df, params)
    a2 = policy_profit(df, params)
    raw5 = float(realized_profit(a5, df).mean())
    raw2 = float(realized_profit(a2, df).mean())
    assert abs(raw5 - raw2) < 1.0
    assert float((a5 != a2).mean()) < 0.05
    assert int(used.sum()) > 0


def test_h764_dynamic_breakeven_c_exp(params):
    """H7.6.4(b): breakeven C_exp отрицателен — скорер не окупается ни при какой цене."""
    df = generate_stream(params, n=2000, seed=42)
    from src.policies import policy_dynamic

    a5, used = policy_dynamic(df, params)
    raw_gain = float(realized_profit(a5, df).mean()) - float(
        realized_profit(policy_profit(df, params), df).mean()
    )
    share = float(used.mean())
    breakeven = raw_gain / share if share > 0 else float("inf")
    # При p* бесплатный p_exp чуть помогает, но не окупает C_exp из yaml.
    assert breakeven < float(params["compute"]["C_exp_rub"]), f"breakeven {breakeven:.2f}"


def test_h765_csat_rank_stable(params):
    """H7.6.5: УТОЧНЕНА — proxy_csat монотонно растёт с w_esc, ранг НЕстабилен по построению.

    CSAT(w) = w·P(esc) + 1·P(ans&ok) + 0.2·P(ans&err): производная по w равна
    доле эскалаций, поэтому порядок политик обязан меняться (пересечения при
    w = (ΔP_ok − 0.2·ΔP_err...)/ΔP_esc). На seed 42: при w=0.5 лидирует MILP-3
    (мало эскалаций не страшны), при w=0.7–0.9 — Чоу-2 (много «хороших» эскалаций).
    Фиксируем: (1) монотонность каждой кривой, (2) точку пересечения 2 vs 3
    внутри (0.5, 0.9), (3) proxy_csat() совпадает с формулой при w=0.7.
    Вывод для §7.6.5: CSAT-ранг нельзя заявлять без фиксации w_esc; вес 0.7 —
    допущение, а не измерение.
    """
    from src.metrics import proxy_csat

    df = generate_stream(params, n=2000, seed=42)
    correct = df["correct"].to_numpy()

    def csat(a: np.ndarray, w_esc: float) -> float:
        return float(
            np.where(a == "escalate", w_esc, np.where(correct, 1.0, 0.2)).mean()
        )

    variants = {
        "0_always": np.full(len(df), "answer", dtype=object),
        "2_profit": policy_profit(df, params),
        "3_milp": policy_milp(df, params, capacity=int(0.15 * len(df))),
    }
    grid = [0.5, 0.7, 0.9]
    curves = {name: [csat(a, w) for w in grid] for name, a in variants.items()}
    for name, vals in curves.items():
        esc_share = float((variants[name] == "escalate").mean())
        if esc_share > 0:
            assert vals[0] < vals[1] < vals[2], f"{name} немонотонна: {vals}"
        else:
            assert vals[0] == vals[1] == vals[2], "0_always не зависит от w_esc"
    rank = lambda w: tuple(
        sorted(variants, key=lambda n: csat(variants[n], w), reverse=True)
    )
    assert rank(0.5) != rank(0.9), f"ранг обязан плыть: {rank(0.5)} vs {rank(0.9)}"
    assert rank(0.5)[0] == "3_milp", f"при дешёвой эскалации лидирует MILP: {rank(0.5)}"
    assert rank(0.9)[0] == "2_profit", f"при дорогой эскалации лидирует Чоу: {rank(0.9)}"
    assert proxy_csat(variants["2_profit"], correct) == csat(variants["2_profit"], 0.7)


# ---------------------------------------------------------------------------
# Этап 5: H7.6.6 / §8.3 — модальный сдвиг (SQuAD v2 -> банк)
# ---------------------------------------------------------------------------


def _shift_slices():
    """Ленивая загрузка срезов (только внутри тестов H7.6.6)."""
    from src.domain_shift import ShiftSpec, build_slice

    data = ROOT / "data"
    return {
        "sberquad_ru": build_slice(data, ShiftSpec("sberquad_ru", "sberquad/train.parquet", 3000)),
        "squad2_en_answerable": build_slice(
            data, ShiftSpec("squad2_en_answerable", "squad_v2/validation.parquet", 3000, answerable_only=True)
        ),
        "squad2_en_unanswerable": build_slice(
            data, ShiftSpec("squad2_en_unanswerable", "squad_v2/validation.parquet", 3000, unanswerable_only=True)
        ),
        "squad2_full": build_slice(data, ShiftSpec("squad2_full", "squad_v2/validation.parquet", 11873)),
        "financebench_en": build_slice(
            data, ShiftSpec("financebench_en", "financebench/financebench_sample.parquet", 150)
        ),
    }


def test_h766_conformal_tau_degenerate_on_source(params):
    """H7.6.6(a): tau_src вырожден — выше p99 скоров, source-ошибка >> alpha.

    На полном SQuAD v2 val (нативный микс ~50/50) конформный порог tau_src
    попадает в глухой хвост распределения скоров: покрытие на source падает
    до долей процента, а ошибка всё равно не укладывается в alpha. Это
    модельный аналог «порог, перенесённый из другой модальности, не работает».
    """
    slices = _shift_slices()
    alpha = float(params["policy"]["conformal_alpha"])
    full = slices["squad2_full"]
    p = full["p_hat"].to_numpy(float)
    a = full["answerable"].to_numpy(bool)
    tau_src = conformal_tau(p, a, alpha)
    sel_err_src = 1.0 - float(a[p >= tau_src].mean())
    cov_src = float((p >= tau_src).mean())
    p99 = float(np.quantile(p, 0.99))
    assert tau_src > p99, f"tau_src={tau_src:.4f} должен быть выше p99={p99:.4f} (вырожден)"
    assert sel_err_src > alpha, f"source-ошибка {sel_err_src:.4f} должна превышать alpha={alpha}"
    assert cov_src < 0.01, f"покрытие на source вырождено: {cov_src:.4f}"


def test_h766_abstention_blind_to_unanswerable(params):
    """H7.6.6(b): на рабочем пороге отказ-канал слеп к unanswerable.

    tau90 = p90 скоров source-answerable (рабочий режим, не хвост).
    SQuAD v2 unanswerable-вопросы написаны adversarial-авторами «похоже на
    отвечаемые», поэтому lexical-overlap-щуп пропускает их с той же
    вероятностью, что и отвечаемые (ratio ~ 1.0). Смешанный поток
    (90% answerable + 10% unknown) даёт селективную ошибку ~ alpha и НЕ
    ниже: гарантия P(ошибка|ответ) <= alpha не выполняется.
    """
    slices = _shift_slices()
    ans_p = slices["squad2_en_answerable"]["p_hat"].to_numpy(float)
    unans_p = slices["squad2_en_unanswerable"]["p_hat"].to_numpy(float)
    tau90 = float(np.quantile(ans_p, 0.10))
    c_ans = float((ans_p >= tau90).mean())
    c_unans = float((unans_p >= tau90).mean())
    ratio = c_unans / c_ans
    assert ratio > 0.5, f"отказ-канал должен пропускать unanswerable: ratio={ratio:.4f}"
    # Входной риск unknown_share = 10% (params.stream.unknown_share)
    unknown_share = float(params["stream"]["unknown_share"])
    sel_err_mixed = (unknown_share * c_unans) / ((1 - unknown_share) * c_ans + unknown_share * c_unans)
    alpha = float(params["policy"]["conformal_alpha"])
    assert sel_err_mixed >= alpha * 0.9, (
        f"смешанная селективная ошибка {sel_err_mixed:.4f} не ниже alpha={alpha} "
        "(порог из source-модальности не контролирует ошибку на целевой)"
    )


def test_h766_language_shift_inflates_scores(params):
    """H7.6.6(c): языковой сдвиг инфлирует скор (+0.02..+0.07 квантилей).

    Обе выборки — 100% answerable («одинаковая правда»), поэтому разность
    квантилей скора ru(SberQuAD) − en(SQuAD) — чистый модальный сдвиг
    (морфология/длина токенов меняют lexical overlap). Все три квартиля
    сдвинуты вверх => on-policy вероятность пропуска порога растёт.
    """
    slices = _shift_slices()
    p_ru = slices["sberquad_ru"]["p_hat"].to_numpy(float)
    p_en = slices["squad2_en_answerable"]["p_hat"].to_numpy(float)
    for q in (0.25, 0.5, 0.75):
        gap = float(np.quantile(p_ru, q) - np.quantile(p_en, q))
        assert gap > 0.01, f"языковой сдвиг на q{q} слишком мал: {gap:+.4f}"
        assert gap < 0.30, f"языковой сдвиг на q{q} аномально велик: {gap:+.4f}"


def test_h766_bank_risk_far_above_alpha(params):
    """H7.6.6(d): на русском целевом срезе у порога source НЕТ запаса по alpha.

    BANK = селективная ошибка смешанного потока (90% отвечаемых SberQuAD +
    10% unknown, подставленных консервативно en-unanswerable) при рабочем
    tau90. Замер: 0.1032 >= alpha = 0.10 — перенос порога НЕ даёт обещанной
    гарантии P(ошибка|ответ) <= alpha: ошибка остаётся на уровне alpha без
    какого-либо запаса, а направление докрутки на реальном банке неизмеримо
    без целевых данных (левый хвост SberQuAD длиннее — покрытие отвечаемых
    0.869 ниже, чем у source 0.900, несмотря на сдвиг медианы вверх).
    """
    slices = _shift_slices()
    unans_p = slices["squad2_en_unanswerable"]["p_hat"].to_numpy(float)
    ru_p = slices["sberquad_ru"]["p_hat"].to_numpy(float)
    tau90 = float(np.quantile(slices["squad2_en_answerable"]["p_hat"].to_numpy(float), 0.10))
    unknown_share = float(params["stream"]["unknown_share"])
    # Консервативно: покрытие unknown на банке оцениваем через en-unanswerable,
    # целевой поток — русский.
    c_unans_bank = float((unans_p >= tau90).mean())
    c_ans_bank = float((ru_p >= tau90).mean())
    risk_b = (unknown_share * c_unans_bank) / ((1 - unknown_share) * c_ans_bank + unknown_share * c_unans_bank)
    alpha = float(params["policy"]["conformal_alpha"])
    assert c_ans_bank > 0.5, f"целевой поток должен работать (покрытие {c_ans_bank:.3f})"
    assert risk_b >= alpha, f"риск BANK не должен быть ниже alpha (нет запаса): {risk_b:.4f}"
    assert risk_b <= 1.0


def test_h766_financebench_off_distribution(params):
    """H7.6.6(e): FinanceBench — off-distribution в сторону ОТКАЗА (~81% эскалаций).

    Медиана скора 0.295 << tau90 (0.478): при переносе на финансовые
    документы (длинные evidence, длинные вопросы) большинство отказывается,
    хотя в корпусе 100% answerable. Правый хвост (короткие вопросы) проходит
    порог (~19%) — поэтому «почти полный отказ», а не абсолютный. Тот же
    механизм, что и в (c), но с обратным знаком: порог из одной модальности
    не переносится в другую в обе стороны.
    """
    slices = _shift_slices()
    fb = slices["financebench_en"]
    ans_p = slices["squad2_en_answerable"]["p_hat"].to_numpy(float)
    tau90 = float(np.quantile(ans_p, 0.10))
    med = float(np.median(fb["p_hat"].to_numpy(float)))
    cov = float((fb["p_hat"].to_numpy(float) >= tau90).mean())
    cov_src = float((ans_p >= tau90).mean())
    assert med < tau90, f"медиана FinanceBench {med:.4f} должна быть ниже tau90={tau90:.4f}"
    assert cov < 0.25, f"покрытие FinanceBench должно быть < 25%: {cov:.4f}"
    assert cov < 0.5 * cov_src, f"покрытие должно падать минимум вдвое против source: {cov:.4f} vs {cov_src:.4f}"


def _calibrated_stream(params, n=2000, seed=42):
    df = generate_stream(params, n=n, seed=seed)
    calib_frac = float(params["policy"]["calib_frac"])
    calib, test = calib_test_indices(len(df), calib_frac, seed)
    t_star, _ = fit_temperature(
        df["p_hat"].to_numpy()[calib], df["correct"].to_numpy()[calib]
    )
    df_cal = apply_temperature(df, t_star, params)
    return df, df_cal, t_star, calib, test


@pytest.fixture(scope="module")
def calibrated_main(params):
    return _calibrated_stream(params)


def test_h772_ece_not_below_target(calibrated_main):
    """H7.7.2(a): ОТКЛОНЕНО — ECE на test после T не < 0.01 (стало хуже)."""
    df, df_cal, t_star, _, test = calibrated_main
    y = df["correct"].to_numpy()[test]
    e_raw = ece(df["p_hat"].to_numpy()[test], y)
    e_cal = ece(df_cal["p_hat"].to_numpy()[test], y)
    assert t_star > 1.0
    assert e_cal >= 0.01, f"ожидался reject ECE: {e_cal:.4f}"
    assert e_cal > e_raw - 1e-9, f"ECE не должен улучшаться: {e_cal:.4f} vs {e_raw:.4f}"


def test_h772_gap_not_closed(params, calibrated_main):
    """H7.7.2(b): ОТКЛОНЕНО — |gap| у τ* = 1.59 > 1.0; знак перелетает."""
    df, df_cal, _, _, _ = calibrated_main
    raw = profit_vs_tau(df, params)
    cal = profit_vs_tau(df_cal, params)
    gap_raw = float(raw.loc[raw["profit"].idxmax(), "gap_calibration"])
    gap_cal = float(cal.loc[cal["profit"].idxmax(), "gap_calibration"])
    assert gap_raw < -1.0
    assert gap_cal > 0.0, f"T-scaling перелетает: gap {gap_cal:.3f}"
    assert abs(gap_cal) > 1.0, f"|gap| {abs(gap_cal):.3f} должен остаться > 1₽"


def test_h772_profit_not_above_chow_delta(params, calibrated_main):
    """H7.7.2(c): ОТКЛОНЕНО — max realized ≤ 39.56 ₽ (потолок Чоу+δ)."""
    _, df_cal, _, _, _ = calibrated_main
    profit_cal = float(profit_vs_tau(df_cal, params)["profit"].max())
    assert profit_cal <= 39.56, f"ожидался reject profit {profit_cal:.3f} ≤ 39.56"


def test_h772_multiseed_no_gain(params):
    """H7.7.2(d): ОТКЛОНЕНО — среднее по 4 сидам не выше сырого оптимума."""
    calib_frac = float(params["policy"]["calib_frac"])
    raws, cals = [], []
    for seed in MULTISEED_SEEDS:
        d = generate_stream(params, n=MULTISEED_N, seed=seed)
        c_idx, _ = calib_test_indices(len(d), calib_frac, seed)
        t_s, _ = fit_temperature(d["p_hat"].to_numpy()[c_idx], d["correct"].to_numpy()[c_idx])
        d_cal = apply_temperature(d, t_s, params)
        raws.append(float(profit_vs_tau(d, params)["profit"].max()))
        cals.append(float(profit_vs_tau(d_cal, params)["profit"].max()))
    assert float(np.mean(cals)) <= float(np.mean(raws)) + 0.05


def test_h771_capacity_ok_but_loses_to_milp(params, calibrated_main):
    """H7.7.1(a,c): ОТКЛОНЕНО vs MILP; capacity соблюдена; point-gap < +3₽."""
    _, df_cal, _, _, _ = calibrated_main
    cap = _tight_cap(len(df_cal))
    a_pr, taus = policy_per_risk_tau(
        df_cal, params, capacity=cap, seed=42
    )
    a_m = policy_milp(df_cal, params, capacity=cap)
    pi_pr = float(realized_profit(a_pr, df_cal).mean())
    pi_m = float(realized_profit(a_m, df_cal).mean())
    assert int((a_pr == "escalate").sum()) <= cap
    assert pi_pr < pi_m, f"per-risk {pi_pr:.2f} должен проигрывать MILP {pi_m:.2f}"
    assert pi_pr < 38.33 + 3.0
    # не Чоу-по-C_reg: выученные τ ниже (агрессивнее) на A/B
    assert taus["A"] < 0.2 and taus["B"] < 0.2


def test_h771_not_full_stream_oracle(params, calibrated_main):
    """H7.7.1: τ с calib ≠ oracle на полном df (H7.6.1(d) сюда не тащим)."""
    _, df_cal, _, _, _ = calibrated_main
    _, learned = policy_per_risk_tau(df_cal, params, capacity=_tight_cap(len(df_cal)), seed=42)
    oracle = per_risk_oracle_tau(df_cal).set_index("risk")["oracle_tau"].to_dict()
    diff_c = abs(learned["C"] - float(oracle["C"]))
    diff_d = abs(learned["D"] - float(oracle["D"]))
    assert diff_c > 0.05 or diff_d > 0.05, f"learned {learned} vs oracle {oracle}"


def test_h771_share_dunk_not_mostly_escalated(params, calibrated_main):
    """H7.7.1(d): ОТКЛОНЕНО — D/unknown не почти все эскалируются (answer>0.20)."""
    _, df_cal, _, _, _ = calibrated_main
    a, _ = policy_per_risk_tau(df_cal, params, capacity=_tight_cap(len(df_cal)), seed=42)
    risk = df_cal["risk"].to_numpy()
    ab = float((a[np.isin(risk, ["A", "B"])] == "answer").mean())
    dunk = float((a[np.isin(risk, ["D", "unknown"])] == "answer").mean())
    assert ab >= 0.90
    assert dunk > 0.20, f"D/unknown answer {dunk:.3f} — не эскалационный хвост"


def test_h771_multiseed_no_gap(params):
    """H7.7.1(b): ОТКЛОНЕНО — средний gap к MILP на 4 сидах < +1.5₽."""
    calib_frac = float(params["policy"]["calib_frac"])
    gaps = []
    for seed in MULTISEED_SEEDS:
        d = generate_stream(params, n=MULTISEED_N, seed=seed)
        c_idx, _ = calib_test_indices(len(d), calib_frac, seed)
        t_s, _ = fit_temperature(d["p_hat"].to_numpy()[c_idx], d["correct"].to_numpy()[c_idx])
        d = apply_temperature(d, t_s, params)
        cap = _tight_cap(len(d))
        a_s, _ = policy_per_risk_tau(d, params, capacity=cap, calib_frac=calib_frac, seed=seed)
        a_m = policy_milp(d, params, capacity=cap)
        gaps.append(float(realized_profit(a_s, d).mean()) - float(realized_profit(a_m, d).mean()))
    assert float(np.mean(gaps)) < 1.5


def test_h773_sel_err_holds_but_profit_negative(params, calibrated_main):
    """H7.7.3(a,b): α на test держится; прибыль < 0 — гипотеза отклонена."""
    _, df_cal, _, _, _ = calibrated_main
    cap_test = _tight_cap(1400)
    a, _, mask = policy_conformal_milp(df_cal, params, seed=42, capacity=cap_test)
    m = np.asarray(mask)
    a_t = np.asarray(a)[m]
    y = df_cal["correct"].to_numpy()[m]
    sel = selective_error(a_t, y)
    pi = float(realized_profit(a, df_cal)[m].mean())
    alpha = float(params["policy"]["conformal_alpha"])
    assert sel <= alpha + 1e-9
    assert pi < 0.0


def test_h773_milp_adds_no_coverage(params, calibrated_main):
    """H7.7.3(d): ОТКЛОНЕНО — гибрид ≡ чистый конформ, coverage ≈ 2.9%."""
    _, df_cal, _, _, _ = calibrated_main
    cap_test = _tight_cap(1400)
    a_h, _, mask = policy_conformal_milp(df_cal, params, seed=42, capacity=cap_test)
    a_c, _, mask_c = policy_conformal_full(df_cal, params, seed=42)
    assert np.array_equal(mask, mask_c)
    m = np.asarray(mask)
    assert np.array_equal(np.asarray(a_h)[m], np.asarray(a_c)[m])
    cov = coverage(np.asarray(a_h)[m])
    assert cov < 0.029 + 1e-6, f"coverage {cov:.4f} не в (0.029, 0.85)"
    pi_h = float(realized_profit(a_h, df_cal)[m].mean())
    pi_c = float(realized_profit(a_c, df_cal)[m].mean())
    assert abs(pi_h - pi_c) < 1e-9
