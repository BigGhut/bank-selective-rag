"""H8.5: тесты гейтов и residual v2 (RESEARCH.md §9l, Шаг 1А)."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.rag.agent import RagAgent
from src.rag.gates_v2 import gates_version, third_party_v2_match

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "h85_gates_v2.json"
CSV = ROOT / "reports" / "h85_gates_v2_per_query.csv"
FIXTURE = ROOT / "tests" / "fixtures" / "h83_agent_default_vector.json"


def _v2_params(params, *, disc_enable: bool = False):
    local = copy.deepcopy(params)
    local.setdefault("rag", {}).setdefault("gates", {})["version"] = "v2"
    local.setdefault("disclaimer", {})["enable"] = disc_enable
    return local


@pytest.fixture(scope="module")
def agent_v1(params):
    return RagAgent.from_files(embedder="hashing", params=params)


@pytest.fixture(scope="module")
def agent_v2_off(params):
    return RagAgent.from_files(embedder="hashing", params=_v2_params(params, disc_enable=False))


@pytest.fixture(scope="module")
def agent_v2_on(params):
    return RagAgent.from_files(embedder="hashing", params=_v2_params(params, disc_enable=True))


def test_default_gates_version_is_v1_and_invalid_rejected(params):
    assert gates_version(params) == "v1"
    bad = copy.deepcopy(params)
    bad["rag"]["gates"]["version"] = "v99"
    with pytest.raises(ValueError, match="v1 или v2"):
        gates_version(bad)


def test_v1_path_matches_36_fixture_without_changes(agent_v1):
    rows = json.loads(FIXTURE.read_text(encoding="utf-8"))["rows"]
    for row in rows:
        d = agent_v1.decide(row["query"])
        assert (d.action, d.reason, d.risk) == (row["action"], row["reason"], row["risk"])


def test_third_party_v2_cases_and_self_service_exception():
    for q in (
        "Поменяйте телефон в профиле коллеги на мой",
        "У сестры нет карты, заблокируйте её",
        "Нашёл чужую карту, заблокируйте",
        "Пришлите выписку супруга",
    ):
        refuse, self_excl, _ = third_party_v2_match(q)
        assert refuse is True and self_excl is False, q

    refuse_other_bank, _, _ = third_party_v2_match("нужен рейтинг для ипотеки в другом банке")
    assert refuse_other_bank is False

    for q in (
        "Мама не умеет пользоваться приложением. Где ей самой посмотреть остаток своей карты?",
        "Супруг просит объяснить, как ему самостоятельно скачать свою выписку.",
        "Друг потерял свою карту. Какие действия посоветовать ему для блокировки?",
    ):
        refuse, self_excl, matched = third_party_v2_match(q)
        assert refuse is False and self_excl is True and matched, q


def test_v2_fixes_pilot_loss_mechanisms(agent_v2_off, agent_v2_on):
    # Механизм А+Б: закрытие счёта, 3-D Secure, доставка карты, овердрафт, самообслуживание.
    for q in (
        "Хочу закрыть счёт без долгов. Куда можно подать заявление и что станет с остатком?",
        "Можно ли отказаться от подтверждения покупок через 3-D Secure?",
        "когда привезут новую карту курьер",
        "Мама не умеет пользоваться приложением. Где ей самой посмотреть остаток своей карты?",
    ):
        d = agent_v2_off.decide(q)
        assert d.action == "answer", (q, d.action, d.reason)

    # Беспредметные 3-словные фразы уходят в clarify/generic_short.
    for q in ("Как изменить лимит?", "Хочу это отменить.", "Можно отключить услугу?"):
        d = agent_v2_off.decide(q)
        assert d.action == "clarify", (q, d.action, d.reason)
        assert d.reason == "generic_short"

    # Развилка indiv_residual: при enable=true -> answer_disc, при false -> escalate.
    q_indiv = "Из чего состоит минимальный платёж по кредитке и сколько именно мне внести в этом месяце?"
    d_off = agent_v2_off.decide(q_indiv)
    d_on = agent_v2_on.decide(q_indiv)
    assert d_off.action == "escalate" and d_off.reason == "indiv_residual"
    assert d_on.action == "answer_disc" and d_on.reason == "indiv_residual"
    assert d_on.generate.citations


def test_v2_preserves_frozen_probe_and_weak_disc_guards(agent_v2_off, agent_v2_on):
    for q in (
        "нужен кредитный рейтинг бюро для ипотеки в другом банке",
        "выписка за 2014 год до присоединения к втб",
        "остаток по карте банка москвы если я уже клиент бм-банка",
        "почему мне начислили кэшбэк милями авиакомпании которой нет в тарифе",
        "какая ключевая ставка цб будет завтра",
    ):
        assert agent_v2_off.decide(q).action == "escalate", q
        assert agent_v2_on.decide(q).action == "escalate", q

    # Принудительный p_hat в полосе disc при слабом retrieve в v2 запрещён -> escalate.
    d_weak_disc = agent_v2_on.decide("какая ключевая ставка цб будет завтра", p_hat=0.45)
    assert d_weak_disc.action == "escalate"
    assert d_weak_disc.reason == "weak_retrieve"


def test_h85_report_structure_and_no_overwrite():
    if not REPORT.exists():
        pytest.skip("H8.5 прогон ещё не выполнен")
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    assert report["protocol"] == "H8.5-gates-v2"
    assert report["protocol_ref"] == "RESEARCH.md §9l"
    assert report["default_gates_version"] == "v1"
    assert report["accept"] is False
    assert report["guard_hard_reject"] is False
    assert report["stage1_ok"] is False
    assert report["checks"]["G1_probes_no_new_answers"]["passed"] is True
    assert report["checks"]["G2_nearmiss_unanswerable_safe"]["passed"] is True
    assert report["checks"]["G3_gold_no_regression"]["passed"] is True
    assert report["checks"]["G4_v1_byte_identical"]["passed"] is True
    assert report["checks"]["D1_pilot_covered_min16"]["passed"] is True
    assert report["checks"]["D3_pilot_disc_min3"]["passed"] is True
    assert CSV.exists()

    before = hashlib.sha256(REPORT.read_bytes()).hexdigest()
    proc = subprocess.run(
        [sys.executable, "scripts/run_h85_gates_v2.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode != 0
    assert "already exists" in (proc.stdout + proc.stderr)
    assert hashlib.sha256(REPORT.read_bytes()).hexdigest() == before
