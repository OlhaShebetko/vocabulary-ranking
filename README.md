# vocabulary-ranking

Програмний прототип методу багатокритеріального ранжування англомовної лексики за об’єктами та контекстом зображення, розроблений у межах кваліфікаційної роботи магістра.

На вході — локальне зображення, цільовий CEFR і кількість рекомендацій. На виході — рейтинг слів із частковими оцінками, інтегральною оцінкою та provenance. API-сервера, вебінтерфейсу та бази даних немає.

## Метод і моделі

Послідовність: RGB preprocessing → YOLO objects → BLIP caption/context → нормалізовані кандидати → п’ять критеріїв → normalization layer → Weighted Sum → TOP-K.

| Компонент | Реалізація |
|---|---|
| Детектор | Ultralytics `yolo11n.pt`, assets `v8.3.0` |
| Captioning | `Salesforce/blip-image-captioning-base`, revision `82a37760796d32b1411fe092ab5d4e227313294b` |
| Semantic | `openai/clip-vit-base-patch32`, revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |
| Лексична нормалізація | simplemma; у v2 criterion-context також spaCy і WordNet |

Критерії: **Visual** — confidence, площа, кількість і положення об’єктів; **Semantic** — CLIP image–text compatibility; **CEFR** — відповідність цільовому рівню; **Educational** — нормована логарифмована частотність; **Context** — композиція явних контекстних свідчень. Усі scores bounded до `[0,1]`. Default normalization — identity. Це автоматичні proxy-оцінки, а не підтверджені людські судження чи виміряні результати навчання.

**Загальний CLI і історичний frozen Proposed v2 — різні режими.** Фінальний v2 використовує v1 candidate generator та окремий v2 context для scorer-ів; Educational/Context мають нульові фінальні ваги. `configs/pipeline.json` — робочий приклад загального pipeline, а не заміна historical sealed configuration. Подробиці — [PUBLICATION.md](docs/PUBLICATION.md).

## Структура

```text
src/vocabulary_ranking/  models, vision, context, vocabulary, criteria,
                        cefr, lexical, ranking, pipeline, inference,
                        resources, datasets, evaluation, v2
scripts/                підготовка даних/NLP, запуск, tuning, freeze, evaluation
configs/                конфігураційні приклади та дослідницькі протоколи
requirements/           платформні lock-файли та v2 NLP-залежності
tests/                  unit tests, synthetic fixtures, opt-in integration tests
docs/                   технічні інструкції
results/                лише явно дозволені scripts і компактні підсумки
data/                   інструкції; зовнішні файли отримуються окремо
```

## Середовище й установлення

Package metadata: Python ≥3.10. Історичні lock-файли призначені для **macOS ARM64 / Python 3.14**, а не для всіх платформ. PyTorch/CUDA потрібно встановлювати сумісно з власною платформою. Звичайна інсталяція з діапазонами версій не гарантує точного історичного відтворення.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[inference,v2,diagnostics,datasets,dev]'
python -m pip install -r requirements/v2-nlp.txt
```

Для історичного платформного набору версій доступні `requirements/inference-macos-arm64-py314.lock.txt` та `requirements/publication-macos-arm64-py314.lock.txt`. NLP-ресурси v2 готуються через `python scripts/prepare_v2_nlp.py`; це окреме завантаження, не частина unit tests. Див. [MODEL_SETUP.md](docs/MODEL_SETUP.md) і [V2_DEVELOPMENT.md](docs/V2_DEVELOPMENT.md).

## Зовнішні ресурси

Датасети, ваги, корпуси, похідні lexical CSV і фотографії не входять до Git. Перевірте умови відповідних джерел перед використанням і поширенням.

1. Отримайте EFLLex з [офіційного ресурсу](https://cental.uclouvain.be/cefrlex/static/resources/en/EFLLex.tsv) та SUBTLEX-US з [офіційного ресурсу Ghent University](https://www.ugent.be/pp/experimentele-psychologie/en/research/documents/subtlexus). Потрібна колонка `SUBTL_WF`/`SUBTLWF`, не raw count.
2. Підготуйте локальні ресурси:

```bash
python -m vocabulary_ranking prepare-lexical-resources \
  --efllex /path/to/EFLLex.tsv --subtlex-us /path/to/SUBTLEX-US.txt --output-dir data
```

Утворяться `data/cefr.csv`, `data/lexical_statistics.csv`, профілі та metadata з контрольними сумами. Реальні значення не генеруються мовною моделлю. Деталі — [data/README.md](data/README.md).

3. Завантажте pinned моделі, а потім перевірте кеш:

```bash
python -m vocabulary_ranking download-models --cache-dir .cache/models
python -m vocabulary_ranking download-models --cache-dir .cache/models --offline
```

4. Для реального smoke test на власній фотографії:

```bash
python -m vocabulary_ranking smoke-test-models \
  --image /path/to/image.jpg --cache-dir .cache/models --device cpu
```

Smoke test реально виконує моделі; offline cache має бути підготовлений. Підтримуються статичні JPG/JPEG, PNG, WEBP; encoded format має відповідати розширенню. EXIF orientation виправляється, оригінальна RGB-версія зберігається без загального resize.

## Запуск одного зображення

Після створення lexical CSV:

```bash
python -m vocabulary_ranking --image /path/to/image.jpg --level B1 \
  --top-k 5 --config configs/pipeline.json --device cpu --explain --output result.json
```

CLI показує Rank, Word, Visual, Semantic, CEFR, Educational, Context, Final. JSON містить повний `RankingResult`. Доступні `--ranking-method proposed|visual|semantic|cefr|educational`. `proposed` тут означає weighted strategy загального pipeline; ця назва сама по собі не активує frozen v2.

## Переносимий запуск фінального Proposed v2

Цей режим використовує фінальні параметри та ту саму композицію компонентів, що й історичний Proposed v2: незмінний v1 candidate generator, окремий v2 criterion-context, identity normalization, τ = 2. Ваги: Visual = 0.1812244759472397, Semantic = 0.1272227096219571, CEFR = 0.6915528144308032, Educational = Context = 0. Наукові параметри перевіряються за fingerprint; ресурсні шляхи можна змінювати. Це новий inference, **не historical sealed replay**.

Після clone працюйте з кореня репозиторію. Для перевіреного macOS ARM64 / Python 3.14 середовища:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/publication-macos-arm64-py314.lock.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
```

На інших платформах застосовуйте інсталяцію extras вище; точний числовий збіг між платформами не гарантується. Підготуйте EFLLex/SUBTLEX-US командою вище (SUBTLEX-US також приймається як ZIP), потім NLP та моделі:

```bash
python scripts/prepare_v2_nlp.py --directory .cache/v2-nlp
python scripts/prepare_v2_nlp.py --directory .cache/v2-nlp --verify
python -m vocabulary_ranking download-models --cache-dir .cache/models --device cpu
python -m vocabulary_ranking download-models --cache-dir .cache/models --offline --device cpu
python -m vocabulary_ranking proposed-v2 --image /path/to/image.jpg --output result_v2.json
```

Якщо системний Python на macOS повідомляє `CERTIFICATE_VERIFY_FAILED`, задайте довірений CA bundle перед завантаженням: `export SSL_CERT_FILE="$(python -m certifi)"`. Перевірку TLS не вимикайте.

Без `--level` один запуск повертає A2, B1, B2 зі спільними результатами моделей. Один рівень:

```bash
python -m vocabulary_ranking proposed-v2 --image /path/to/image.jpg --level B1 --output result_B1.json
```

Опції `--config configs/proposed_v2.portable.json`, `--resource-dir data`, `--cache-dir .cache/models`, `--nlp-dir .cache/v2-nlp` дозволяють явно задати розташування. Відносні шляхи всередині JSON обчислюються від каталогу конфігурації, CLI overrides — від поточного каталогу. За замовчуванням CPU відповідає історичному runtime; `--device auto` або `--device cuda` змінює лише пристрій виконання. Inference працює offline після підготовки ресурсів та щоразу реально запускає моделі, без читання старих inference-кешів. Навіть для одного виведеного рівня спільна фінальна процедура обчислює всі три CEFR-матриці.

JSON містить objects, caption, обидва context views, повні candidate matrices, усі rankings, TOP-5, п’ять критеріїв, Final, незаповнені позиції та runtime provenance. Консоль показує TOP-5. Scores є автоматичними оцінками, а не експертними висновками. Контрольні суми lexical CSV перевіряються: інша версія ресурсів потребує окремого дослідницького протоколу, а не мовчазної підміни final v2. Missing/invalid resources або зміна наукових параметрів завершують запуск помилкою.

## Експериментальний протокол

Вхідні дані — незалежні анотації, а не прогнози методу. Для COCO використовуються official categories і human captions, для SUN397 — scene labels з обмеженою повнотою еталона. Правила описано у [GROUND_TRUTH.md](docs/GROUND_TRUTH.md).

Dataset A: COCO val2017. Розбиття 80/20 виконується на рівні зображень до розгортання A2/B1/B2; SHA-256 захищає від same-image leakage. Dataset B: детермінована SUN397-підмножина 100 × 20, виключно evaluation-only.

```bash
python -m vocabulary_ranking download-sun397 --help
python scripts/prepare_image_datasets.py --help
python scripts/run_full_experiment.py --help
```

SUN397 mirror надає монолітний архів: автоматичний downloader потребує повного завантаження, але витягає лише вибрані файли. Джерело й revision закріплені; див. [SUN397_ACQUISITION.md](docs/SUN397_ACQUISITION.md).

Загальний protocol runner приймає `--config configs/experiment.json` та `--resume`. Шляхи, анотації і ресурси потрібно підготувати перед реальним запуском. Цей загальний протокол не підміняє спеціальну фінальну v2 процедуру.

V2 scripts: `compare_v2_development.py`, `tune_v2_development.py`, `freeze_v2_final.py`, `evaluate_v2_final.py`. Налаштування дозволено тільки на development. Вкладена схема: grouped outer folds та inner holdout; пошук ваг — anchors і full/sparse Dirichlet, objective — macro NDCG@5. Фінальна конфігурація фіксується до незалежного тестування. Аналіз τ є окремим fixed-weight sensitivity analysis, не автоматичним оновленням final method.

**Історичний final-v2 replay після самого clone недоступний:** потрібні sealed manifests, cached matrices, початкові resources/models, точне середовище та локальні bindings. Оригінальні frozen JSON/checksum збережені локально незмінними та не входять до публікаційного набору. Не можна замінити їх portable JSON і назвати це тим самим історичним seal. Див. [PUBLICATION.md](docs/PUBLICATION.md).

## Тести

```bash
python -m pip install -e '.[inference,dev,diagnostics,v2,datasets]'
python -m pytest -q
```

Звичайні тести використовують mocks і synthetic fixtures; важкі integration tests opt-in. Реальні тести потребують окремих локальних ресурсів та відповідних environment variables. Публікаційні дослідницькі helpers у `results/` можуть потребувати приватного архіву; вони не належать до default `testpaths`.

## Результати й межі відтворення

У `results/` збережено вибрані остаточні aggregate CSV, рисунки та scripts їх перевірки. Оригінальні числа не змінені. Первинні великі результати, зображення, checkpoint-и, проміжні diagnostics і дублікати не публікуються в Git. Зміст і залежності перелічено у [PUBLICATION.md](docs/PUBLICATION.md).

Метрики вимірюють відповідність автоматичному еталону. Відсутність слова в ньому не доводить семантичної неправильності. Демонстраційні рекомендації не є експертними оцінками.

## Ліцензування

Ліцензію власного коду ще не обрано авторкою; цей репозиторій не декларує open-source ліцензію. Ліцензії сторонніх моделей, пакетів і ресурсів діють окремо. Файли даних і фотографії з непідтвердженими умовами поширення не включені.
