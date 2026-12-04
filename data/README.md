# Набори даних і лексичні ресурси

У Git зберігаються інструкції й компактні переліки зображень, а не фото, raw annotations або великі runtime datasets. Для кожного зображення експериментальні записи утворюються на рівнях A2, B1, B2.

## Використані вибірки

| Набір | Фактичний обсяг | Призначення |
|---|---:|---|
| MS COCO val2017 | 5000 зображень / 15000 записів | Dataset A: 4000 development (12000 записів), 1000 internal test (3000 записів) |
| SUN397 subset | 100 сцен × 20 = 2000 зображень / 6000 записів | Dataset B: cross-domain evaluation-only |
| MS COCO train2017 subset | 2000 зображень / 6000 записів | Окремий фінальний v2 blind holdout |

Офіційний COCO: [сторінка отримання](https://cocodataset.org/#download), [умови використання](https://cocodataset.org/#termsofuse). Потрібні `val2017`, за потреби `train2017`, та `annotations_trainval2017` з `instances_val2017.json`, `captions_val2017.json`, `instances_train2017.json`, `captions_train2017.json`.

Офіційний SUN397: [Princeton University](https://vision.princeton.edu/projects/2010/SUN/). За недоступності оригінального binary endpoint застосовується pinned mirror [zhengli97/SUN397_Dataset](https://huggingface.co/zhengli97/SUN397_Dataset/tree/99bbf6ad18ca4f01e47f8f96ca1a8b7e53cb235a). Це SUN397, а не інший датасет. Downloader потребує повного archive, але витягає лише 100 × 20 зображень; див. [SUN397_ACQUISITION.md](../docs/SUN397_ACQUISITION.md).

## Опубліковані переліки

- `manifests/coco_val2017_images.csv`: 5000 image IDs, relative filenames, SHA-256, development/internal split і primary category.
- `manifests/sun397_images.csv`: 2000 group IDs, original SUN relative paths, SHA-256 і scene labels; усі належать cross-domain test.
- `manifests/coco_train2017_holdout_images.csv`: 2000 official image IDs, relative filenames, SHA-256 і primary category.
- `manifests/metadata.json`: seed 42, CEFR levels, кількості, source snapshot hashes і checksums CSV.

Ці переліки експортовано з фактичних локальних dataset/split/holdout artifacts без зміни відбору. Вони не містять captions, segmentation, еталонної релевантності або абсолютних локальних шляхів. Підтверджено унікальність image hashes у кожній вибірці та відсутність SHA-256 overlap між трьома наборами. Усі три CEFR-варіанти зображення мають одну ідентичність і partition.

Переліки дозволяють визначити точний склад історичних вибірок і перевірити отримані файли. Вони **не є** runtime dataset JSON, API split manifest або sealed holdout manifest. Початкові seals/fingerprints не можна переносити на заново створені файли без перевірки. SUN prepared filenames могли бути безпечно виправлені відповідно до encoded format; `relative_image` зберігає оригінальний member path, а SHA-256 визначає байти зображення. За mismatch не підміняйте файл автоматично.

## Підготовка Dataset A і Dataset B

Спочатку підготуйте lexical CSV, як нижче. Отримайте official COCO val2017 та annotations. Для SUN397:

```bash
python -m vocabulary_ranking download-sun397 \
  --output-dir data/SUN397_subset --cache-dir .cache/datasets \
  --seed 42 --categories 100 --per-category 20 --coco-val2017 /path/to/val2017
python scripts/prepare_image_datasets.py \
  --coco-val2017 /path/to/val2017 --coco-annotations /path/to/annotations \
  --sun397 data/SUN397_subset --output-dir data --seed 42
```

Утворюються `dataset_a.json`, `dataset_b.json`, `splits/dataset_a_split.json` і dataset statistics. Grouped stratified 80/20 розбиття Dataset A виконується за фізичними зображеннями до expansion A2/B1/B2; збережений manifest повторно використовується, а не випадково замінюється. SHA-256 захищає від повторення тих самих байтів у різних partitions/datasets. Strict validation узгоджена з runtime preprocessing. Стратифікація COCO враховує категорії без розриву груп; SUN397 має фіксовану кількість зображень кожної вибраної сцени.

Після повторної підготовки порівняйте склад, hashes і partitions з опублікованими CSV. Інша версія вихідних даних або eligibility може змінити результат алгоритмічного відбору; для точного складу орієнтуйтеся на збережені переліки.

## Незалежний COCO train2017 holdout

Вибір проводиться лише за train annotations і валідністю файлів: rarest-label strata, proportional quotas, seeded shuffle (42). Відкидаються exact-hash overlaps із Dataset A/B і duplicates; captions, lexical coverage та прогнозовані метрики не визначають відбір. Після вибору формуються незалежні references з official categories і human captions.

```bash
python scripts/prepare_final_holdout.py \
  --train-root /path/to/train2017 --annotations /path/to/annotations \
  --dataset-a data/dataset_a.json --dataset-b data/dataset_b.json \
  --output data/final_holdout_v2 --seed 42
python scripts/prepare_final_holdout.py --verify --output data/final_holdout_v2
```

Потрібні достатні original train files й lexical CSV. Не перегенеровуйте наявний historical holdout: використовуйте новий output для нового дослідження. Подробиці — [FINAL_HOLDOUT_V2.md](../docs/FINAL_HOLDOUT_V2.md). Після завершеного оцінювання повторне використання цього набору для аналізу не робить його знову untouched.

## Лексичні ресурси

- [EFLLex](https://cental.uclouvain.be/cefrlex/static/resources/en/EFLLex.tsv): CEFR A1–C1; для lemma використовується перший рівень із додатною частотою.
- [SUBTLEX-US, Ghent University](https://www.ugent.be/pp/experimentele-psychologie/en/research/documents/subtlexus): `SUBTL_WF` / `SUBTLWF`, частотність на мільйон слів.

```bash
python -m vocabulary_ranking prepare-lexical-resources \
  --efllex /path/to/EFLLex.tsv --subtlex-us /path/to/SUBTLEX-US.zip --output-dir data
```

Результат: `cefr.csv` (`word,cefr`), `lexical_statistics.csv` (`word,frequency`), профілі та metadata. Ресурси не створюються мовною моделлю. Portable final-v2 перевіряє hashes відповідних таблиць і відхиляє несумісну версію.

Tuning дозволено лише на Dataset A development; internal test, SUN397 і blind holdout не використовуються для fitting normalization чи вибору ваг/порогів/моделей. Умови розповсюдження зображень та зовнішніх ресурсів перевіряйте окремо; вони не ліцензуються цим репозиторієм. Synthetic fixtures розміщено в `tests/fixtures/`.
