# Метод багатокритеріального ранжування англомовної лексики на основі аналізу об’єктів і контексту зображень засобами глибокого навчання

`vocabulary-ranking` — програмна реалізація методу, розробленого в межах кваліфікаційної роботи магістра. Метод формує англомовні лексичні рекомендації за змістом зображення та цільовим рівнем CEFR.

Програма завантажує зображення, виявляє об’єкти моделлю **YOLO11n**, генерує опис за допомогою **Salesforce/blip-image-captioning-base**, формує лексичних кандидатів і використовує **openai/clip-vit-base-patch32** для оцінювання семантичної відповідності. Результат — TOP-5 слів для A2, B1 або B2 з критеріальними та інтегральними оцінками.

## Можливості та критерії

- Оброблення локальних JPG/JPEG, PNG і WEBP із перевіркою відповідності формату розширенню.
- Генерація й нормалізація кандидатів за виявленими об’єктами та описом зображення.
- Обчислення п’яти критеріїв:

| Критерій | Призначення |
|---|---|
| Visual | Візуальна вираженість: впевненість, площа, кількість і положення об’єктів |
| Semantic | Семантична відповідність слова зображенню за CLIP |
| CEFR | Відповідність складності слова цільовому рівню |
| Educational | Частотний показник навчальної доцільності |
| Context | Придатність за контекстними свідченнями |

- Нормалізація, зважене агрегування, детерміноване сортування та збереження JSON.
- Підготовка наборів даних, development-only налаштування, baseline, абляційне й незалежне оцінювання.

**Фінальний Proposed v2 обчислює всі п’ять критеріїв, але ваги Educational і Context дорівнюють нулю.** Ваги Visual, Semantic та CEFR становлять відповідно `0.1812244759472397`, `0.1272227096219571`, `0.6915528144308032`; τ = 2, нормалізація — identity. Цей запуск використовує незмінний v1 candidate generator та окремий v2 контекст для критеріїв.

Основні технології: Python, PyTorch, Transformers, Ultralytics, Pillow, NumPy, simplemma, spaCy і WordNet. Вебінтерфейс та API-сервер не реалізовані.

## Дані та лексичні ресурси

- **MS COCO val2017:** 5000 зображень; 4000 development і 1000 internal test.
- **SUN397:** 100 категорій × 20 зображень; 2000 зображень для міждоменного оцінювання.
- **MS COCO train2017:** окрема контрольна вибірка 2000 зображень для фінального blind holdout.
- **EFLLex:** CEFR-лексикон A1–C1; **SUBTLEX-US:** частотність `SUBTL_WF`.

Кожне експериментальне зображення оцінюється для A2/B1/B2. Розбиття виконується за фізичними зображеннями, а налаштування дозволено лише на development. Офіційні анотації COCO та scene labels SUN397 використовуються для незалежних від прогнозів автоматичних еталонів. Деталі й опубліковані переліки зображень — [data/README.md](data/README.md), правила еталонів — [GROUND_TRUTH.md](docs/GROUND_TRUTH.md).

## Структура

```text
src/vocabulary_ranking/  моделі даних, аналіз зображень, кандидати, критерії,
                        ранжування, pipeline, ресурси, datasets, evaluation, v2
scripts/                підготовка, налаштування, запуск і перевірка експериментів
configs/                параметри методу та експериментальних процедур
requirements/           залежності та платформні lock-файли
tests/                  тести й synthetic fixtures
docs/                   технічна документація
data/                   інструкції та компактні переліки зображень
results/                вибрані остаточні таблиці експериментів
```

## Установлення

Пакет вимагає Python ≥3.10. Перевірений точний набір залежностей — **macOS ARM64 / Python 3.14 / CPU**:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/publication-macos-arm64-py314.lock.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
```

Для іншої платформи встановіть сумісний PyTorch/torchvision і пакет з extras:

```bash
python -m pip install -e '.[inference,v2,diagnostics,datasets,dev]'
python -m pip install -r requirements/v2-nlp.txt
```

Точний числовий збіг на інших платформах не гарантується. Підготовку моделей, revisions і вимоги середовища наведено в [MODEL_SETUP.md](docs/MODEL_SETUP.md).

## Підготовка ресурсів

Отримайте [EFLLex](https://cental.uclouvain.be/cefrlex/static/resources/en/EFLLex.tsv) та [офіційний SUBTLEX-US](https://www.ugent.be/pp/experimentele-psychologie/en/research/documents/subtlexus). Приймаються текстовий SUBTLEX-US або його ZIP.

```bash
python -m vocabulary_ranking prepare-lexical-resources \
  --efllex /path/to/EFLLex.tsv --subtlex-us /path/to/SUBTLEX-US.zip --output-dir data
python scripts/prepare_v2_nlp.py --directory .cache/v2-nlp
python -m vocabulary_ranking download-models --cache-dir .cache/models --device cpu
python -m vocabulary_ranking download-models --cache-dir .cache/models --offline --device cpu
```

На macOS за помилки `CERTIFICATE_VERIFY_FAILED` задайте довірений CA bundle: `export SSL_CERT_FILE="$(python -m certifi)"`. Перевірку TLS не вимикайте. Ваги й ресурси завантажуються окремо; їхні умови використання діють незалежно від коду проєкту.

## Запуск фінального Proposed v2

Працюйте з кореня репозиторію та передайте власне зображення:

```bash
python -m vocabulary_ranking proposed-v2 \
  --image /path/to/image.jpg --output result_v2.json
```

Без `--level` повертаються три рейтинги A2/B1/B2 зі спільними результатами моделей. Для одного рівня:

```bash
python -m vocabulary_ranking proposed-v2 \
  --image /path/to/image.jpg --level B1 --output result_B1.json
```

Опції `--config`, `--resource-dir`, `--cache-dir`, `--nlp-dir` задають розташування конфігурації й ресурсів. За замовчуванням використовується `configs/proposed_v2.portable.json` і CPU; `--device auto` або `--device cuda` змінює пристрій виконання. Відносні шляхи JSON обчислюються від каталогу конфігурації, CLI overrides — від поточного каталогу.

Консоль показує TOP-5; JSON містить об’єкти, caption, контекст, кандидатів, критеріальні матриці, повні рейтинги, Final, незаповнені позиції та provenance. Кожен запуск реально виконує моделі; попередні inference-кеші не потрібні. Спільна фінальна процедура обчислює всі три CEFR-матриці навіть за виведення одного рівня.

## Експерименти та перевірка

Підготовка даних і порядок незалежного оцінювання: [EXPERIMENT_RUNBOOK.md](docs/EXPERIMENT_RUNBOOK.md). Налаштування ваг: [V2_TUNING.md](docs/V2_TUNING.md). SUN397: [SUN397_ACQUISITION.md](docs/SUN397_ACQUISITION.md).

```bash
python -m pytest -q
```

Основні тести використовують mocks і synthetic fixtures. Реальні integration tests потребують окремих ресурсів та явного ввімкнення.

## Обмеження

Автоматичні рекомендації не є експертно підтвердженими оцінками або вимірюванням результативності навчання. Відсутність слова в автоматичному еталоні не доводить його семантичної неправильності. Еталони SUN397 обмежені назвами сцен. TOP-5 може бути неповним за малої кількості кандидатів.

Датасети, ваги, великі анотації та inference-кеші не входять до Git. Переносимий inference відокремлений від точного historical sealed replay; технічні обмеження останнього описано в [PUBLICATION.md](docs/PUBLICATION.md). Ліцензію власного коду авторкою ще не визначено; ліцензії сторонніх компонентів застосовуються окремо.
