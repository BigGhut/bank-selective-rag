# Bank Selective RAG

Селективный RAG-агент для первой линии контакт-центра банка. Вместо максимизации accuracy при стратегии «отвечать всегда» система оптимизирует **ожидаемую бизнес-прибыль на обращение** с учётом асимметричной стоимости ошибки (регуляторные и операционные риски), лимита операторов и стоимости вычислений.

```text
π(x) -> {answer, answer_with_disclaimer, clarify, escalate, refuse}
```

Целевая функция:

$$\max \mathbb{E}[U] = P(\text{accept}) \cdot (R_{\text{success}} - C_{\text{error}} \cdot \text{FDR}) + P(\text{abstain}) \cdot (R_{\text{escalate}} - C_{\text{operator}}) - C_{\text{compute}}$$

Схема архитектуры доступна в [RAG_Agent_Architecture.pdf](RAG_Agent_Architecture.pdf).

## Ключевые возможности

- **Гибридный retrieval:** BM25 + dense-эмбеддинги, опциональный реранкинг и оценка уверенности `p_hat` на уровне retrieval (независимо от генератора).
- **Гейты и контроль отказов:** обнаружение нерелевантных, внедоменных (OOD) и неполностью покрытых запросов (`refuse`, `clarify`, `escalate`).
- **Экономические политики принятия решений:**
  - порог Чоу по классу риска (`policy_profit`) и расширение с дисклеймерным ярусом (`policy_profit_disc`, `src/disc.py`);
  - оптимизация с лимитом операторских слотов через MILP (`scipy.optimize.milp`);
  - конформная калибровка и анализ SLA-фронтира / чувствительности к издержкам.
- **Опциональная генерация LLM:** extractive-режим по умолчанию без тяжёлых весов; поддержка локальной LLM (`GigaChat3-10B` в FP8 или bf16 + int8 с CPU offload) с цитированием источников `[chunk_id]`, детектором деградации генерации и автоматическим fallback на extractive.
- **Воспроизводимый eval-контур:** фиксированный `seed=42`, единая конфигурация параметров в `config/params.yaml`, bootstrap-интервалы и автотесты на `pytest`.

## Результаты

### Робастность RAG-агента (`scripts/eval_robustness.py`, 36 запросов: 20 золотых + 16 OOD/проб)

| Метрика | Значение | Комментарий |
|---|---|---|
| Non-Degradation Rate | **1.000** (36/36) | Контроль непокрытого остатка уводит пограничные OOD-запросы в `escalate` |
| Retrieval Size Robustness | **1.000** (36/36) | Решение инвариантно к `top_k` в диапазоне `{1, 3, 5, 10, 15, 20}` |
| Retrieval Order Robustness | **1.000** (36/36) | Инвариантность к перестановке кандидатов до вычисления `p_hat` |

### LLM baseline (`scripts/rag_llm_smoke.py`, eval-набор из 20 запросов, RTX 3060 12 GB)

- `hit@5 = 1.00` (20/20) в extractive и LLM-режимах (`GigaChat3-10B-A1.8B-bf16`, `int8` + `cpu_offload`).
- Политика решений зависит от retrieval-оценки `p_hat`, а не от генератора (17 `answer` / 3 `escalate`).
- Встроенный фильтр повторов перехватывает зацикливание greedy-декодинга и откатывается на extractive-ответ.

## Быстрый старт

Требования: Python 3.11+ (проверено на 3.13), `pandas`, `numpy`, `scipy`, `pyyaml`, `pytest`.

```bash
pip install -r requirements.txt

# Запуск тестов
python -m pytest tests -q

# Smoke-прогон политик на синтетическом потоке
python scripts/smoke_run.py

# Консольный RAG-агент (один вопрос или REPL)
python scripts/ask.py "какой у меня остаток по карте"
python scripts/ask.py

# Локальный веб-MVP (http://127.0.0.1:8765)
python scripts/mvp.py

# Проверка робастности и LLM smoke-тест (без загрузки весов)
python scripts/eval_robustness.py
python scripts/rag_llm_smoke.py --no-llm --limit 5
```

Запуск с локальной LLM (веса скачиваются в локальный кэш `.hf/`):

```bash
python scripts/download_llm.py --model ai-sage/GigaChat3-10B-A1.8B-bf16
python scripts/rag_llm_smoke.py --llm --model ai-sage/GigaChat3-10B-A1.8B-bf16 --quantization int8 --limit 5
```

## Структура репозитория

```text
bank-selective-rag/
├── config/params.yaml        # параметры издержек, рисков, порогов и политик
├── src/
│   ├── economics.py          # пороги Чоу и расчёт ожидаемой прибыли
│   ├── policies.py           # политики 0-5, MILP при лимите слотов, конформный отбор
│   ├── disc.py               # политика с дисклеймерным ярусом
│   ├── calibrate.py          # температурное масштабирование уверенности
│   ├── metrics.py            # ECE, AUROC, AURC, bootstrap CI
│   ├── stream.py             # генератор синтетического потока обращений
│   └── rag/                  # гибридный поиск, гейты, p_hat, реранкер, LLM и MVP
├── scripts/                  # CLI, веб-MVP, загрузка данных/весов и эксперименты
├── tests/                    # модульные и интеграционные тесты (pytest)
├── reports/                  # структурированные JSON/CSV-отчёты экспериментов
└── RAG_Agent_Architecture.pdf
```

## Данные и лицензии

Внешние датасеты (`FinanceBench`, `SberQuAD`, `SQuAD v2`) и веса моделей не хранятся в репозитории и загружаются отдельно через `scripts/download_datasets.py` и `scripts/download_llm.py`. Подробности по лицензиям — в [NOTICE.md](NOTICE.md). Персональные данные в проекте не используются.
