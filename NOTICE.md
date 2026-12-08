# Атрибуция данных (лицензии)

Синтетический поток `src/stream.py` — основной объект эксперимента.
Файлы `data/*.parquet` — локальный кэш, не распространяются
(см. `.gitignore`), получаются через `scripts/download_datasets.py`.

| Датасет | Источник | Лицензия | Использование |
|---|---|---|---|
| FinanceBench (150) | `PatronusAI/financebench` | CC-BY-NC-4.0 | только учебный бенчмарк; НЕ коммерческий контур |
| SberQuAD (45328/5036) | `kuznetsoffandrey/sberquad` | unknown | внутренний морфологический якорь; не юр. фундамент |
| SQuAD v2 (130319/11873) | `rajpurkar/squad_v2` | CC-BY-SA-4.0 | калибровка отказа; share-alike на производные |

При публикации производных от SQuAD v2 соблюдайте CC-BY-SA-4.0.
При цитировании MASSIVE/banking77 (если добавите) — CC-BY-4.0 + CITATION.
Подробно: `RESEARCH.md` §5, §8.2.
