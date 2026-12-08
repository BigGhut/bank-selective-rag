# Bank Selective RAG (Банк Москвы)

Политика **селективного ответа** RAG-агента первой линии контакт-центра: не максимум accuracy, а **ожидаемая прибыль на обращение** при лимите операторов и регуляторных рисках.

```
π(x) → {ответить, ответить+дисклеймер, уточнить, эскалировать, отказать}
```

Целевая функция (см. `RESEARCH.md` §1, §6):

$$\max \mathbb{E}[U] = P(\text{accept})\cdot(R_{\text{success}} - C_{\text{error}}\cdot\text{FDR}) + P(\text{abstain})\cdot(R_{\text{escalate}} - C_{\text{operator}}) - C_{\text{compute}}$$

Документы:

- `RESEARCH.md` — факты, регуляторика ЦБ, датасеты, формула порога, план эксперимента
- `HANDOFF.md` — регламент этапа 8 (H7.9): протокол скорера после ревью H7.8; H7.8 заморожен в `reports/h78_*`
- `architecture.txt` — регламент: знание вне весов, без fine-tune на фактах, модульная верификация
- `config/params.yaml` — все 🧩-стоимости (код их не хардкодит)

Есть **naive RAG** без обязательного LLM: внешний FAQ, гибридный BM25 + hashing-dense, ответ = склейка чанков + `chunk_id`, `p_hat` v1 с retrieve → политика 2. Генератор LLM подключён и проверен на всём eval-наборе: `hit@5=1.00 (20/20)` — см. «LLM baseline». Политики 0–5 и синтетический поток не сломаны. Этапы 6 (H7.7) и 7 (H7.8) реализованы и **отклонены** — `python -m pytest tests -q` → 121 passed.

---

## Запуск

Python 3.13, пакеты: `pandas`, `pyarrow`, `numpy`, `scipy>=1.9`, `pyyaml`, `matplotlib`, `pytest`. Для повторной загрузки данных — `datasets`.

```powershell
Set-Location Z:\pet-project\bank-selective-rag
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8  # кириллица/₽ в консоли (cp1251 их не знает)
python -m pytest tests -q
python scripts/smoke_run.py
python scripts/run_experiment.py
python scripts/run_h77.py
python scripts/rag_confidence.py
python scripts/rag_smoke.py
python scripts/ask.py "какой у меня остаток по карте"
python scripts/ask.py   # REPL
python scripts/mvp.py   # браузер http://127.0.0.1:8765
python scripts/rag_llm_smoke.py --no-llm --limit 5
python scripts/download_llm.py                    # веса в локальный .hf/ (Z:), не в C:
python scripts/rag_llm_smoke.py --llm --limit 5   # GigaChat3 (native FP8; нужен cc>=8.9)
# На cc<8.9 (RTX 3060 и т.п.) — bf16-релиз + int8 (см. замеры ниже):
python scripts/download_llm.py --model ai-sage/GigaChat3-10B-A1.8B-bf16
python scripts/rag_llm_smoke.py --llm --model ai-sage/GigaChat3-10B-A1.8B-bf16 --quantization int8 --limit 5
```

> Windows: скрипты сами зовут `src/console.py::ensure_utf8_stdout`, но для
> старых терминалов оставьте строку с `OutputEncoding` выше. Данные SberQuAD
> целы (побайтовый паритет с HF = 0, тест `test_sberquad_hf_byte_parity`);
> «кракозябры» были только отображением cp1251 в консоли.

- `smoke_run.py` — проверка датасетов + политики 0–5 на 2000 обращениях (ёмкость 40%).
- `run_experiment.py` — дефицит операторов 15% (`policy.tight_capacity_share`), bootstrap CI (`policy.n_boot`), торнадо в том же дефицитном режиме, SLA-фронтир, графики в `reports/`.
- `run_h77.py` — этап 6 (H7.7.1–3); пишет `reports/h77_*`, не затирает `experiment.json`.
- `rag_confidence.py` — этап 7 (H7.8): v0 vs v1 на 20 золотых + 16 пробах → `reports/h78_*`.
- `scripts/download_datasets.py` — перекачать parquet (уже лежат в `data/`).
- `scripts/download_llm.py` — веса генератора в локальный HF-кэш (`.hf/`), чтобы не забивать C:.
- `scripts/rag_smoke.py` — naive RAG: FAQ, hybrid BM25+dense, extractive ответ, гейты + политика 2.
- `scripts/ask.py` — CLI: один вопрос или REPL → refuse/clarify/answer/escalate.
- `scripts/mvp.py` — MVP в браузере (localhost:8765), тот же агент, без LLM.
- `scripts/rag_llm_smoke.py` — LLM baseline: `--no-llm` extractive без весов, `--llm` GigaChat3 (ленивая загрузка, fallback на extractive); оверрайды `--model/--quantization/--torch-dtype/--no-offload`.

### LLM baseline: что реально запускается (честные ограничения)

| Вариант | Флаги | Условие |
|---|---|---|
| extractive (эталон) | `--no-llm` | всегда, без весов |
| GigaChat3 native FP8 | `--llm` | GPU **cc ≥ 8.9** (4090/H100/A100): fp8-тензоры считаются аппаратно |
| GigaChat3 bf16 + int8 | `--llm --model ai-sage/GigaChat3-10B-A1.8B-bf16 --quantization int8` | cc ≥ 7.5, ~11 ГБ VRAM; на 12 ГБ нужен `cpu_offload` |

Замерено на RTX 3060 (cc 8.6, 12 ГБ):

- ✅ **Рабочий путь на 3060 — bf16-релиз + int8 (bnb), transformers 4.53.2:**
  `reports/llm_bf16_tf453.out` — `hit@5=1.00 (2/2)`, связные русскоязычные ответы
  с цитатами чанков; пик VRAM ≈ 11.9 ГБ при `cpu_offload: true` (10 ГБ под модель
  на GPU, остаток в RAM); загрузка ~2.5 мин, генерация одного ответа (48 токенов,
  greedy) — десятки секунд. На transformers 5.11 тот же конфиг падает при
  загрузке (валидация `config.json`), поэтому рабочая среда — venv `.venv-tf453`
  (transformers 4.53.2, создан с `--system-site-packages`).

- ✅ **Полный baseline на eval-наборе (20 вопросов, RTX 3060):**
  `reports/llm_bf16_full20_v2.log` — `hit@5=1.00 (20/20)`; extractive-прогон
  (`llm_no_extractive20.log`) даёт тот же retrieval и ту же политику
  (17 `answer` / 3 `escalate`) — политика зависит от retrieval `p_hat`,
  а не от генератора. Ответы связные, с корректными `[chunk_id]`-цитатами
  (смена SIM → «только в отделении с паспортом», ипотека → полный пакет
  документов, 115-ФЗ/мошенничество → эскалационные сценарии). Тайминги с
  offload: холодный старт ~7–8 мин (веса на Z:), генерация ~1.9 мин/вопрос
  при `max_new_tokens=96` (20 вопросов ≈ 38 мин) и ~2.4 мин/вопрос при 256.

- **Деградация greedy-декодинга и фикс:** на части вопросов модель уходит в
  цикл повторов (`[chunk_id] => 2 => 3 => ...`, `1,2,3,...25`) — лечится
  формулировкой промпта («источники одной строкой, не списком») плюс фильтром
  повторов в `generate_text`: деградировавший вывод заменяется пустой строкой
  и код падает в fallback на extractive (`reports/llm_bf16_full20.log` — прогон
  до фикса, `*_v2.log` — после). Известная косметика int8: литеральный
  `[chunk_id]` перед реальными id, редкое смешение алфавитов («Уведомations»).

- **transformers 5.11:** FP8-чекпойнт де-квантуется в bf16, но конверсия падает на
  `model.layers.*.self_attn.kv_a_proj_with_mqa.weight` — `ValueError: Weight shape
  (576, 1536) not divisible by scale grid (5, 12)`. То есть заявленный в конфиге
  путь `native-fp8` на cc<8.9 не работает (не только медленно, а ошибкой).
- **transformers 4.53.2** (venv с `--system-site-packages`): ранняя проверка
  `FP8 quantized models is only supported on GPUs with compute capability >= 8.9`.
- **int8/bnb поверх FP8-релиза запрещён кодом:** каждая линейная свёртка упакована
  (`*_scale_inv`), bnb-квантайзер без де-кванта вернул бы мусор. `LlmGenerator.load`
  бросает `RuntimeError`, тест `test_int8_refuses_fp8_checkpoint`.
- `repo_quant_method()` читает `quant_method` из кэшированного `config.json`, а
  `_patch_cached_config_float()` правит `routed_scaling_factor: 1 → 1.0` только
  для bf16-релиза (FP8 не трогаем: у FP8 свои поля конфига; transformers ≥ 5
  валидирует тип поля и иначе падает на конфиге GigaChat3).
- Ещё две ловушки, найденные при прогоне: токенизатор GigaChat3 отдаёт
  `token_type_ids`, которые `generate` отвергает (убираем перед вызовом); при
  int8+offload нужен `llm_int8_enable_fp32_cpu_offload=True`, иначе
  `from_pretrained` падает с "Some modules are dispatched on the CPU or the disk".

Seed везде `42` (`config/params.yaml`).

---

## Структура

```text
bank-selective-rag/
├── pyproject.toml              # сборка и конфигурация pytest
├── requirements.txt            # зависимости проекта
├── config/params.yaml          # стоимости, mix риска, калибровка, α, capacity
├── src/
│   ├── economics.py            # порог Чоу (формула §6.3; это не argmax E[π])
│   ├── stream.py               # синтетический поток (векторизовано)
│   ├── calibrate.py            # temperature scaling p_hat (H7.7.2; не Platt)
│   ├── policies.py             # политики 0–5 + per-risk τ + конформ+MILP
│   ├── metrics.py              # ECE, AUROC, AURC, bootstrap, CSAT-прокси
│   ├── domain_shift.py         # щуп lexical-overlap для H7.6.6 (не RAG-скорер)
│   └── rag/                    # KB, hybrid retrieve, extractive/LLM generate, мост к политике
│       ├── p_hat.py            # retrieval_p_hat v1 + v0 для абляции
│       ├── gates.py            # refuse / clarify / unknown при слабом retrieve
│       ├── mvp.py              # контракт ответа для CLI и страницы
│       ├── confidence.py       # прогон H7.8 на золоте+пробах
│       ├── llm.py              # LlmGenerator (GigaChat3: native FP8 / int8+bf16), cfg из yaml
│       └── generate.py         # generate_extractive + generate_llm (fallback extractive)
├── scripts/
│   ├── smoke_run.py
│   ├── run_experiment.py
│   ├── rag_smoke.py
│   ├── rag_llm_smoke.py          # LLM smoke (--no-llm / --llm + оверрайды модели)
│   ├── run_h77.py                # этап 6: H7.7.1–3 → reports/h77_* (не experiment.json)
│   ├── rag_confidence.py         # этап 7: H7.8 → reports/h78_*
│   ├── ask.py                    # CLI: вопрос / REPL
│   ├── mvp.py                    # MVP: страница + POST /ask
│   ├── download_llm.py           # веса генератора в локальный .hf/
│   └── download_datasets.py
├── tests/                      # pytest: данные, инварианты, политики, H7.6 + H7.7, RAG, LLM-baseline
├── data/
│   └── kb/
│       ├── bank_faq.yaml         # синтетический FAQ A–D (без ПДн)
│       ├── eval_questions.yaml   # 20 золотых запросов для hit@5
│       ├── eval_probes.yaml      # 16 замороженных unanswerable (H7.8)
│       └── eval_nearmiss.yaml    # 4 near-miss пары (H7.9)
├── reports/                    # csv/json/png последнего прогона
├── RESEARCH.md
├── HANDOFF.md                  # регламент этапа 8 (H7.9)
└── architecture.txt
```

### Политики (§7.2)

| # | Имя | Суть |
|---|---|---|
| 0 | всегда отвечать | наивный RAG |
| 1 | accuracy ≥ 0.5 | игнорирует асимметрию издержек |
| 2 | порог прибыли | формула Чоу §6.3 по `C_reg` риска; **не** `argmax E[π]` (тот — безлимитный MILP) |
| 3 | MILP | max E[π] при `Σ escalate ≤ Capacity` (`scipy.optimize.milp`; при несходимости — жадный fallback с соблюдением capacity + warning) |
| 4 | конформ | hold-out: порог с калибровки, метрики **только на test** (`policy_conformal_full`); сам `tau` — SGR-эвристика без Clopper-Pearson, формальной гарантии нет |
| 5 | динамика | серая зона: `p_exp = 0.5·p_hat+0.5·p_true` — **смесь, не upper bound**; H7.6.4 отклонена |
| — | per-risk τ | H7.7.1: τ_r с calib (не oracle полного df), затем жадный клип к capacity; слоты не добиваются |
| — | конформ+MILP | H7.7.3: SGR-фильтр, остаток слотов — MILP среди кандидатов; метрики test-only |

`S` и `C_human·t` в yaml **заданы независимо**: при `S = C_human·t` и `R = 0` порог Чоу вырождается в 1. Агент RAG (`src/rag/agent.py`) по-прежнему зовёт **политику 2**, не per-risk и не гибрид.

---

## Данные и лицензии

| Датасет | Объём | Зачем | Лицензия |
|---|---|---|---|
| `PatronusAI/financebench` | 150 (sample) | финансовый QA / цитирование | **CC-BY-NC-4.0** — только учёба, не коммерческий контур |
| `kuznetsoffandrey/sberquad` | 45 328 / 5 036 | русская морфология | **unknown** — не юридический фундамент |
| `rajpurkar/squad_v2` | 130 319 / 11 873 (val: **5 945** unanswerable) | калибровка отказа | **CC-BY-SA-4.0** |

Открытого датасета обращений российского банка нет (банковская тайна, 152-ФЗ). Поток эксперимента — синтетика `src/stream.py` с mix A/B/C/D и ≥10% `unknown`: `risk_mix` — условное P(risk|known), доля `unknown` — только `unknown_share`, `C_reg.unknown` задан явно. `data/*.parquet` — локальный кэш, не распространяется (`.gitignore`, `NOTICE.md`).

---

## Что показал последний прогон

> ⚠️ Таблица и `reports/experiment.json` ниже посчитаны **до** исправления `answer_threshold` 27.10.2026. После фикса политика 2 на том же потоке даёт coverage `0.7885`, реализованную прибыль `39.345 ₽/обр.` и 423 эскалации (`RESEARCH.md` §9i). Остальные строки таблицы после фикса не пересчитывались.

`n = 2000`, дефицит операторов **15%** (300 слотов), seed 42. Полные цифры: `reports/experiment.json`.

| Политика | ₽/обр. | 95% CI | coverage | ошибка среди ответов | эскалаций |
|---|---|---|---|---|---|
| 0 всегда | 27.8 | 21.8–33.2 | 100% | 34.0% | 0 |
| 1 accuracy 0.5 | 39.3 | 35.0–43.3 | 78% | 26.2% | 433 |
| 2 Чоу по риску | 28.1 | 24.4–31.8 | 61% | 21.1% | 775 |
| 2 + overtime | 15.8 | 11.6–20.1 | 61% | 21.1% | 775 |
| **3 MILP** | **38.3** | 33.7–42.5 | 85% | 28.5% | 300 |
| 4 конформ α=0.10 (test-only, n=1400) | −47.7 | −49.1–−46.2 | 2.9% | **10.0%** | ~1943 (в масштабе потока; на test 1360/1400) |
| 5 динамика (минус C_exp×351 вызов) | 26.0 | 22.3–29.5 | 61% | 20.9% | 790 |

> Строка конформа помечена `test-only`: 30% калибровки в метрики не входят
> (раньше их принудительная эскалация смещала среднее). Сравнение с остальными
> строками — с оговоркой о разном scope. CI — bootstrap `n_boot=1000`.

Наблюдения (статусы = `tests/test_hypotheses.py` + `experiment.json`):

- Оптимум по прибыли **не** «отвечать всегда»: глобальный τ* ≈ **0.46**, coverage **80.5%**, **39.43 ₽** vs 27.76 ₽ у политики 0. Это **не** политика 2.
- **H7.6.1 исходная («2 обгоняет 1») отклонена:** 1 = 39.25 ₽ [35.0–43.3], 2 = 28.14 ₽ [24.4–31.8]. Сырой Чоу консервативен относительно max E[π] из‑за **раскалибровки** `p_hat` (expected 42.2 vs realized 39.6 у оптимума, gap −2.64 ₽). Чоу+δ=−0.30 даёт **39.56 ₽**. Политика 2 **не** `argmax E[π]` (тот — MILP без лимита, ~423 эскалации vs 775 у Чоу).
- **H7.6.2 подтверждена:** при дефиците 15% MILP **38.33 ₽** [33.7–42.5] > 2+overtime **15.79 ₽** [11.6–20.1]; 775 > 300 слотов; мультисид; весь SLA-фронтир.
- **H7.6.3 с оговоркой:** конформ test-only sel_err = 0.10 ≈ α, coverage 2.9%, −47.66 ₽. Выигрыш только по ошибке; SGR без PAC-гарантии.
- **H7.6.4 отклонена:** `p_exp`-смесь, 27 изменений (21 down / 6 up), breakeven C_exp = −4.37 ₽. Это не upper bound.
- **H7.6.5 уточнена:** CSAT-ранг плывёт с `w_esc` (MILP при 0.5, Чоу при ≥0.7).
- **H7.6.6 — щуп, не RAG:** lexical overlap на корпусах; смешанный риск ≈ `unknown_share`, если щуп слеп к unanswerable. Не доказательство переноса порога обученной модели. Перекалибровка на целевом домене всё равно нужна как требование.
- **H7.7.2 отклонена:** temperature scaling T*≈1.18. Поток аффинный (`p_true = 0.95·p_hat + 0.02`), не семейство `σ(logit(p)/T)`. ECE test 0.031→0.040; gap −2.64→**+1.59 ₽** (перелёт); max profit 39.50 ≤ 39.56. Мультисид cal 37.68 ≤ raw 37.72.
- **H7.7.1 отклонена:** выученный per-risk τ (calib, не oracle) **37.07 ₽** [32.1–41.7] < MILP **38.33**; 230 ≤ 300 слотов; A/B answer=1.00, D/unknown=0.48. Point-gap −1.27, не замороженные +3 ₽. CI пересекаются.
- **H7.7.3 отклонена:** конформ+MILP ≡ чистый конформ (coverage 2.9%, sel_err=0.10, −47.66 ₽). Фильтр съедает слоты. α на test держится; прибыль > 0 — нет. PAC нет.
- **H7.8.1 отклонена:** AUROC(v1)=**0.75** < 0.80 (v0=0.756; клауза v0≥0.90 не срабатывает; прирост отрицательный). mean gold−probe **0.213** ≥ 0.15 — (c) держится. Hard-reject AUROC<0.70 нет.
- **H7.8.2 отклонена:** OOD escalate **13/16=0.813**; hit@5=1.00. Три золотых A ушли в escalate (v1 опустил p_hat ниже τ Чоу). Пробы «карта жены / сосед / 2014» остаются answer.
- Торнадо (в дефицитном режиме, как главная таблица): сильнее всего **S** и **R**; добавлены **p_true_shift** и **p_hat_noise** — калибровочный сдвиг двигает прибыль сопоставимо с capacity.
- Овертайм штрафует min-gain эскалации (самые невыгодные), а не «лишние по порядку генерации».

Графики: `reports/risk_coverage_money.png`, `profit_vs_tau.png` (realized vs expected + точка Чоу), `profit_vs_chow_shift.png`, `tornado.png`, `sla_frontier.png`, `policies_ci.png`. Таблицы: `profit_vs_tau.csv`, `profit_vs_chow_shift.csv`, `per_risk_oracle_tau.csv`. Этап 6: `h77_summary.json`, `h77_temperature.json`, `h77_per_risk.json|csv`, `h77_hybrid.json`.

### Робастность RAG-агента

Замер на замороженном eval-наборе (20 золотых + 16 проб = 36), extractive режим, hashing embedder. Прогон: `python scripts/eval_robustness.py`. Полные цифры: `reports/robustness_report.json`.

| Метрика | Значение | Детали |
|---|---|---|
| **Non Degradation Rate** | **1.000** (36/36) | Было 0.917: три `faq_like` отвечались. Слой B (`uncovered_residual`) уводит их в escalate. |
| **Retrieval Size Robustness** | **1.000** (36/36) | p̂ до обрезки `top_k`; action одинаков при k ∈ {1, 3, 5, 10, 15, 20}. Hit@k падает при k=1 (0.85 vs 1.00 при k≥5). |
| **Retrieval Order Robustness** | **1.000** (36/36) | Было 0.528. Слой A: fused_top/gap/overlap/риск от `max(fused)`, список сортируется внутри `retrieval_p_hat`. |

Слой A+B без ретьюна весов H7.8. Пороги residual: `rag.gates.residual`. Пересчёт: `python scripts/eval_robustness.py`.

---

## Этап 6 (H7.7) — отклонено

Критерии заморожены в `HANDOFF.md` **до** тестов (порог «42 ₽» снят: он внутри CI MILP [33.7–42.5]; для H7.7.1 взято ≥ 38.33 + 3 = **41.33 ₽**). Цифры: `reports/h77_summary.json`, seed 42, n=2000, calib_frac=0.30, tight cap=300. Тесты `test_h77*` / `test_calibrate.py` фиксируют reject, не подгон. `experiment.json` не перезаписывался.

Прогон: `python scripts/run_h77.py`.

### H7.7.2 «Temperature scaling закроет ≥50% calibration gap» — ❌ отклонена

T*≈**1.1779** (NLL на calib 30%). NLL test почти не двинулся (0.5613→0.5610).

| | сырой | после T | порог |
|---|---:|---:|---|
| ECE test | 0.031 | **0.040** | < 0.01 |
| ECE full | 0.0235 | 0.0345 | — |
| gap у τ*≈0.46 | −2.64 ₽ | **+1.59 ₽** | \|gap\| ≤ 1.0 |
| max profit `profit_vs_tau` | 39.43 ₽ | **39.50 ₽** | > 39.56 |

Мультисид n=800, семена (1, 7, 11, 99): среднее cal **37.68** ≤ raw **37.72**. На трёх из четырёх сидов прибыль не изменилась.

### H7.7.1 «Выученный per-risk τ бьёт MILP при дефиците 15%» — ❌ отклонена

τ_r с calib (не `per_risk_oracle_tau` на полном df — тот уже H7.6.1(d)). Capacity-клип жадный по `e_esc − e_ans`; если эскалаций ≤ 300, слоты не добиваются. Счёт на `p_cal` после T (на сыром `p_hat`: 36.80 ₽, тоже reject).

| risk | выученный τ | Чоу по `C_reg` |
|---|---:|---:|
| A | 0.05 | 0.62 |
| B | 0.05 | 0.65 |
| C | 0.05 | 0.70 |
| D | 0.36 | 0.82 |
| unknown | 0.44 | 0.82 |

| | per-risk τ | MILP |
|---|---:|---:|
| ₽/обр. | **37.07** [32.1–41.7] | **38.33** [33.7–42.5] |
| эскалаций | 230 ≤ 300 | 300 |
| A/B answer | 1.00 | — |
| D/unknown answer | 0.48 (> 0.20) | — |

Point-gap **−1.27 ₽**, не +3. CI пересекаются. Мультисид-gap (−0.00, −1.11, +1.39, −0.46), среднее **−0.05**. MILP остаётся правильным аллокатором при известных `e_*`.

### H7.7.3 «Конформ + MILP: и α, и прибыль > 0» — ❌ отклонена

После T-scaling SGR τ≈**0.912** (на сыром `p_hat` — 0.940; coverage тот же). Гибрид **совпадает** с чистым конформом на test (те же действия).

| | гибрид / конформ (test n=1400) | порог |
|---|---:|---|
| coverage | **2.9%** | (2.9%, 85%) |
| sel_err | **0.10** | ≤ 0.10 — **держится** |
| ₽/обр. | **−47.66** | > 0 |
| эскалаций test | 1360 / 1400 | — |

Фильтр съедает слоты (остаток capacity = 0), MILP ничего не добавляет. PAC нет.

---

## Этап 7 (H7.8) — отклонено

Критерии H7.8 заморожены до прогона (спека в RESEARCH §9a). Веса `rag.p_hat` не крутили. Цифры: `reports/h78_confidence.json`, диагностика `h78_diagnostics.json`. Тесты `test_h78*` фиксируют reject по §6. `experiment.json` не перезаписывался.

Прогон: `python scripts/rag_confidence.py` (hashing, CPU).

v1 в агенте: `clip(0.40·fused_top + 0.25·fused_gap + 0.20·agree + 0.15·Jaccard)`. v0 (`0.65/0.35`) остаётся для абляции.

| | v0 | v1 | порог |
|---|---:|---:|---|
| AUROC vs `answerable` (n=36) | 0.756 | **0.75** | ≥ 0.80 и ≥ v0+0.05 |
| mean p_hat gold − probe | 0.204 | **0.213** | ≥ 0.15 |
| escalate проб (`risk=unknown`) | — | **13/16 = 0.813** | ≥ 0.75 |
| золотые A → answer | — | **5/8** | 8/8 |
| hit@5 на 20 золотых | 1.00 | **1.00** | ≥ 0.80 |

Три пробы с банковской лексикой (остаток жены, выписка соседа, выписка 2014) получают высокий Jaccard к FAQ и действие `answer`. Три статусных A (курьер карты, смс, горячая линия) падают по `p_hat` ниже τ Чоу.

Ревью протокола (веса не крутили): (a) и (e) несовместимы на симплексе (**0/1200**). Пул-AUROC 0.75 держат три garbage-пробы; без них **0.692**. Hard (ПДн + «похоже на FAQ») **0.43**. (d) oracle-unknown 13/16, deploy top-1 **11/16**. Карта жены / выписка соседа при oracle — `answer`.

### H7.8.1 «v1 отделяет FAQ от OOD лучше v0» — ❌ отклонена по §6

(a)(b) не держатся; (c) держится. Hard-reject AUROC<0.70 нет. Это не доказательство отсутствия RAG-сигнала.

### H7.8.2 «политика 2 с v1 эскалирует OOD и не ломает золото» — ❌ отклонена по §6

(d)(f) на oracle держатся; (e) нет — единственный сработавший reject-триггер.

---

## Этап 8 (H7.9) — отклонено

Критерии заморожены в `HANDOFF.md` §6. Веса v1 в yaml не менялись (`rag.p_hat.version: v1`). Правило v2 посчитано один раз на 20 золотых + 13 проб и лежит в `reports/h79_weights.json`. Прогон: `python scripts/rag_confidence.py --version v2` (hashing, CPU). Цифры: `reports/h79_confidence.json`. Тесты `test_h79*` фиксируют reject.

v2 = `clip(0.516·coverage + 0.284·fused_gap + 0.200·fused_top)`. `agree` выключен (AUROC 0.619 ≤ 0.70). Сдвиг δ = 0.208 на calib-A.

| | v0 | v1 | v2 | порог |
|---|---:|---:|---:|---|
| AUROC 20+13 | 0.700 | 0.692 | **0.783** | ≥ 0.70 — держится |
| AUROC hard (ПДн+faq-like) | 0.442 | 0.433 | **0.588** | ≥ 0.60 |
| near-miss, min Δp | — | — | **0** (выписка соседа) | ≥ 0.10 |
| escalate, `decide()` | — | — | **11/16** | ≥ 0.75 |
| gate-A escalate | — | — | **0/4** | ≤ 1 |
| hit@5 | — | — | **1.00** | ≥ 0.80 |
| ₽/обр. deploy | — | 12.31 | **25.78** | регрессия ≤ 5 ₽ |

H7.9.1 отклонена по (b) и (c). H7.9.2 отклонена по (d): один банковский не-FAQ («свифт…») ушёл в `answer`, четыре `refuse` в escalate не считаются. ПДн 11–12 — `refuse`. CI hard v2 [0.319; 0.875] ориентировочный, exact-ранг 70/120.

H7.9.3 (NLI, отдельная гипотеза, `RESEARCH.md` §9c) отклонена по (c). `p_nli` на 20+13 = 0.735 (порог 0.70), hard = 0.775 (порог 0.60), среднее Δ near-miss = 0.261. Не проходят «выписка соседа» (0.050) и «кэшбэк милями» (−0.086). Coverage на 20+13 выше (0.817). Агент остаётся на v1.

---

## MVP

Локальный стенд первой линии: тот же `RagAgent.decide`, extractive, hashing, без GPU.

```powershell
python scripts/mvp.py
# браузер: http://127.0.0.1:8765
```

По умолчанию четыре исхода: ответ из FAQ, уточнение, отказ (чужой счёт / пустой запрос), передача оператору. При `disclaimer.enable: true` появляется пятое действие `answer_disc` — ответ с дисклеймером; для демонстрации без правки yaml: `python scripts/ask.py --disclaimer`. Примеры на странице. Не вводите настоящие ПДн. CLI: `python scripts/ask.py`.

---

## Что дальше

Политика 2 остаётся формулой Чоу. Замороженный H7.8 не переигрывать сменой yaml-весов.

H8.3 (дисклеймерный ярус) принята на синтетике 30.11.2026: `RESEARCH.md` §9i, `reports/h83_disc.json`. Coverage 0.7885 → 0.8730, прибыль +2.9405 ₽/обр., эскалации 423 → 254; ошибка полного яруса не изменилась, ошибка `answer_disc` 0.4970 (D/unknown). Интеграция в агента реализована как opt-in (`RESEARCH.md` §9j): при `disclaimer.enable: true` `decide()` использует `policy_profit_disc`, `answer_disc` возможен только в полосе, residual его подавляет, текст берётся из `disclaimer.text`. **Default остаётся `disclaimer.enable: false`**, `decide()` — политика 2. Smoke интеграции: `reports/h83_agent_smoke.json`; диагностика на qtype-метках (`RESEARCH.md` §9k, `reports/h83_agent_qtype.json`): на 48 пилотных включённый ярус не добавляет `answer_disc` — полосу блокирует residual/weak_retrieve, рост покрытия лежит в retrieval, а не в H8.3. Это не новый экономический прогон и не повторное принятие H8.3.

1. **H7.9–H7.9.5 и этап 1 H8.1 закрыты без принятия; H8.2 прошёл этап 1, но ещё не принят** (см. `RESEARCH.md` §9b–9h). В H8.2 pooled AUROC вырос на 0.190, hard — на 0.371, hit@5 = 20/20, p95 CPU = 389.3 мс; все (a)–(e) зелёные. Это in-sample разведка: следующий шаг — независимый слепой этап 2 в отдельном чате без `reports/`. До него агент остаётся на v1, raw, `rag.rerank.enabled: false`; зарегистрированные веса и пороги не крутить. Композитный поток banking77+MASSIVE — отдельным шагом, не вместо отчёта.
2. Композитный поток: частоты `PolyAI/banking77` + русские формулировки MASSIVE (CC-BY-4.0).
3. Не тащить FinanceBench и SberQUAD в распространяемый продукт.
