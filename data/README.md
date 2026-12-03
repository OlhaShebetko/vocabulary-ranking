# Зовнішні дані

Цей каталог у Git містить тільки інструкції. Не публікуються raw datasets, зображення, завантажені архіви, похідні корпусні таблиці та великі manifests.

## Лексичні ресурси

- EFLLex: https://cental.uclouvain.be/cefrlex/static/resources/en/EFLLex.tsv
- SUBTLEX-US: офіційний ресурс Ghent University, frequency per million `SUBTL_WF`/`SUBTLWF`.

```bash
python -m vocabulary_ranking prepare-lexical-resources \
  --efllex /path/to/EFLLex.tsv --subtlex-us /path/to/SUBTLEX-US.txt --output-dir data
```

Результат: `cefr.csv` (`word,cefr`), `lexical_statistics.csv` (`word,frequency`), `efllex_profiles.csv`, `lexical_resources.metadata.json`. Правила детерміновані: single-word normalization; EFLLex mapping до першого A1–C1 рівня з додатною частотою; SUBTLEX frequency не вигадується. Metadata зберігає source hashes і правила. Умови повторного поширення ресурсів потрібно перевіряти окремо.

## Зображення та анотації

COCO: локальні `val2017` і official `instances_val2017.json`/`captions_val2017.json`; train2017 потрібен лише для відповідного окремого holdout. SUN397: оригінальна структура категорій, ClassName.txt; автоматичне отримання описано в `docs/SUN397_ACQUISITION.md`.

```bash
python scripts/prepare_image_datasets.py --coco-val2017 /path/to/val2017 \
  --coco-annotations /path/to/annotations --sun397 /path/to/SUN397 --output-dir data
```

Потрібні вже створені lexical CSV. Розбиття Dataset A зберігається у `splits/dataset_a_split.json`; усі CEFR-варіанти фізичного зображення залишаються разом. Dataset B evaluation-only. Повторне отримання даних не означає тотожності історичному sealed manifest.

Імена `dataset_a.json`, `dataset_b.json`, `final_holdout_v2/`, `raw/`, `SUN397_subset/` зарезервовані для локальної підготовки та виключені з Git. Synthetic fixtures для tests розташовані в `tests/fixtures/`.
