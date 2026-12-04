# Виконання методу та експериментальний протокол

## Новий inference

Установіть середовище й ресурси за [README](../README.md). Штатний фінальний метод:

```bash
python -m vocabulary_ranking proposed-v2 --image /path/to/image.jpg --output result_v2.json
```

Ця команда не читає еталони та не виконує tuning. Формуються A2/B1/B2 результати зі спільною обробкою зображення. Для одного виведеного рівня додайте `--level B1`.

## Підготовка даних

Офіційні джерела, фактичні обсяги, image lists та команди наведено в [data/README.md](../data/README.md). Для SUN397 доступний pinned downloader:

```bash
python -m vocabulary_ranking download-sun397 \
  --output-dir data/SUN397_subset --cache-dir .cache/datasets \
  --seed 42 --categories 100 --per-category 20 \
  --coco-val2017 /path/to/val2017
python scripts/prepare_image_datasets.py \
  --coco-val2017 /path/to/val2017 --coco-annotations /path/to/annotations \
  --sun397 data/SUN397_subset --output-dir data --seed 42
```

Потрібний повний монолітний SUN397 archive; витягаються лише вибрані зображення. Процедура виконує strict image validation і перевірку SHA-256 overlap. Використовуйте нові каталоги для нового експерименту; не перезаписуйте історичні manifests.

## Налаштування та оцінювання

1. Зафіксуйте Dataset A і grouped 80/20 split до розгортання рівнів CEFR.
2. Використовуйте тільки development для вибору параметрів і fitting normalization.
3. Зафіксуйте configuration до internal evaluation.
4. Оцініть internal test і SUN397 з тією самою configuration без retuning.
5. Фінальний v2 blind holdout — окремі 2000 COCO train2017 зображень. Його вибір і перевірки описані в [FINAL_HOLDOUT_V2.md](FINAL_HOLDOUT_V2.md).

Основний generic protocol runner (сам по собі не активує фінальну v2 композицію):

```bash
python scripts/run_full_experiment.py --help
python scripts/run_full_experiment.py --config configs/experiment.json
python scripts/run_full_experiment.py --config configs/experiment.json --resume
```

Перед запуском налаштуйте шляхи datasets/resources та новий output directory. Resume приймає тільки сумісні checkpoint bindings; конфлікт завершує запуск помилкою. Runner оцінює Proposed і чотири baselines, зберігає metrics, ablation, metadata та report. Формули метрик і незалежних references реалізовано в `evaluation/metrics.py` та `datasets/ground_truth.py`; див. [GROUND_TRUTH.md](GROUND_TRUTH.md).

Спеціальні development-only v2 tuning/freeze scripts наведено у [V2_TUNING.md](V2_TUNING.md). Вони потребують початкових evidence/bindings; публічний clone їх не містить. `scripts/evaluate_v2_final.py` — захищений історичний evaluator, а не універсальний запуск переносимого JSON. Не обходьте його seal checks. Завершений blind holdout не є новим untouched test для адаптацій після перегляду його результатів.

## Перевірки

```bash
python scripts/audit_dataset_images.py --help
python -m pytest -q
```

Не прирівнюйте відсутність слова в автоматичному еталоні до доведеної семантичної помилки. Оцінювання SUN397 обмежене scene labels; відбір non-empty gold змінює склад вибірки, а не виправляє сам метод.
