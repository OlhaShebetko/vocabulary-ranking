# Набори даних і лексичні ресурси

## Використані набори даних

| Набір | Обсяг використаної вибірки | Призначення |
|---|---:|---|
| MS COCO val2017 | 5000 зображень / 15000 записів | Набір A: 4000 зображень для налаштування, 1000 — для внутрішнього тестування |
| SUN397 | 100 категорій × 20 = 2000 зображень / 6000 записів | Набір B: лише міждоменне тестування |
| MS COCO train2017 | 2000 зображень / 6000 записів | Окрема контрольна вибірка для незалежного фінального тестування Proposed v2 |

Кожне зображення оцінюється для рівнів A2, B1 і B2. Налаштування параметрів і нормалізації дозволено лише на настроювальній частині набору A. Внутрішня, міждоменна та фінальна контрольна вибірки не використовуються для вибору параметрів.

Офіційні джерела: [MS COCO](https://cocodataset.org/#download) та [SUN397, Princeton University](https://vision.princeton.edu/projects/2010/SUN/). Для COCO потрібні зображення й анотації об’єктів і текстових описів із `annotations_trainval2017`. За недоступності оригінального архіву SUN397 використовується [дзеркало з зафіксованою версією](https://huggingface.co/zhengli97/SUN397_Dataset/tree/99bbf6ad18ca4f01e47f8f96ca1a8b7e53cb235a).

Зображення та великі анотації не включено до репозиторію. Умови використання й поширення зовнішніх ресурсів визначають їхні правовласники; для COCO див. [умови використання](https://cocodataset.org/#termsofuse).

## Розподіл вибірки MS COCO val2017

- **4000 зображень (80 %)** — налаштування параметрів методу;
- **1000 зображень (20 %)** — внутрішнє тестування.

Розподіл виконується на рівні зображень із фіксованим `seed = 42`. Записи одного зображення для рівнів A2, B1 та B2 належать до тієї самої вибірки. Склад і належність зображень наведено в [coco_val2017_images.csv](manifests/coco_val2017_images.csv).

## Переліки використаних зображень

Каталог `manifests/` містить:

- `coco_val2017_images.csv` — ідентифікатори 5000 зображень, назви файлів і належність до настроювальної або внутрішньої тестової вибірки;
- `sun397_images.csv` — перелік 2000 зображень, відносні шляхи та категорії сцен;
- `coco_train2017_holdout_images.csv` — ідентифікатори 2000 зображень фінальної контрольної вибірки;
- `metadata.json` — відомості про джерела, обсяги, рівні CEFR, початкове значення генератора випадкових чисел та контрольні суми переліків.

CSV також містять SHA-256 зображень. Переліки фіксують фактичний склад вибірок, але не замінюють файли даних для виконання експериментів. Межі відтворення історичних досліджень описано в [PUBLICATION.md](../docs/PUBLICATION.md).

## Підготовка наборів даних

Виконуйте команди з кореня репозиторію після підготовки лексичних ресурсів, описаної нижче. Отримайте офіційні зображення COCO та каталог анотацій.

```bash
python -m vocabulary_ranking download-sun397 \
  --output-dir data/SUN397_subset --cache-dir .cache/datasets \
  --seed 42 --categories 100 --per-category 20 --coco-val2017 /path/to/val2017
python scripts/prepare_image_datasets.py \
  --coco-val2017 /path/to/val2017 --coco-annotations /path/to/annotations \
  --sun397 data/SUN397_subset --output-dir data --seed 42
```

Завантаження SUN397 потребує повного архіву, але видобуваються лише вибрані 2000 зображень. Створюються `dataset_a.json`, `dataset_b.json`, `splits/dataset_a_split.json` і звіт про дані. Каталог `splits/` створюється автоматично. Порядок збереження та перевірки розподілу описано в [експериментальному протоколі](../docs/EXPERIMENT_RUNBOOK.md#збереження-розподілу-ms-coco-val2017), отримання SUN397 — у [SUN397_ACQUISITION.md](../docs/SUN397_ACQUISITION.md).

Для підготовки окремої контрольної вибірки COCO train2017:

```bash
python scripts/prepare_final_holdout.py \
  --train-root /path/to/train2017 --annotations /path/to/annotations \
  --dataset-a data/dataset_a.json --dataset-b data/dataset_b.json \
  --output data/final_holdout_v2 --seed 42
python scripts/prepare_final_holdout.py --verify --output data/final_holdout_v2
```

Порівнюйте підготовлені вибірки з опублікованими переліками. Не перезаписуйте збережені дані завершених досліджень; для нових експериментів використовуйте окремі вихідні каталоги. Повторне використання вже оціненої контрольної вибірки не робить її знову незалежною від подальшого налаштування. Процедуру відбору й обмеження наведено в [FINAL_HOLDOUT_V2.md](../docs/FINAL_HOLDOUT_V2.md), загальний порядок роботи — в [EXPERIMENT_RUNBOOK.md](../docs/EXPERIMENT_RUNBOOK.md).

## Лексичні ресурси

- [EFLLex](https://cental.uclouvain.be/cefrlex/static/resources/en/EFLLex.tsv) — лексичний ресурс CEFR A1–C1. Для леми визначається перший рівень із додатною частотою.
- [SUBTLEX-US, Ghent University](https://www.ugent.be/pp/experimentele-psychologie/en/research/documents/subtlexus) — частотність англійських слів на мільйон слів за полем `SUBTL_WF` / `SUBTLWF`.

```bash
python -m vocabulary_ranking prepare-lexical-resources \
  --efllex /path/to/EFLLex.tsv --subtlex-us /path/to/SUBTLEX-US.zip --output-dir data
```

Підтримуються текстовий файл SUBTLEX-US або ZIP-архів. Команда створює `cefr.csv` (`word,cefr`), `lexical_statistics.csv` (`word,frequency`), профілі та метадані оброблення. Фінальний Proposed v2 перевіряє сумісність цих таблиць; докладні вимоги наведено в [PUBLICATION.md](../docs/PUBLICATION.md). Лексичні таблиці отримуються із зазначених джерел, а не генеруються мовною моделлю.
