# Публікаційний набір і відтворюваність

## Політика

Публікуються весь `src/`, `scripts/`, `tests/`, `requirements/`, переносимі research configs, вибрана документація та точний allowlist результатів у `.gitignore`. Git index не змінюється під час підготовки. Локальні datasets, результати й sealed configuration не видаляються.

У `results/` дозволено тільки прямо названі файли. Узагальнені wildcard для всіх CSV/JSON не використовуються. Публікуються scripts аналізу за початковими шляхами, щоб не змінювати ROOT та локальні імпорти. Вони збережені як research utilities, а не як автономні inference entry points.

## Що означають каталоги результатів

- `table_4_6_audit/`: Proposed v2 COCO val2017 development/internal comparison; helper потребує початкового кешу.
- `table_4_7_audit/`: точні ретроспективні SUN397 v2 metrics, а не новий full v2 inference; helper потребує cached matrices та frozen bindings.
- `table_4_9_audit/`: перевірені baseline/proposed blind-holdout aggregates і paired bootstrap.
- `sun397_gold_coverage_audit/`: Full/Non-empty sensitivity, counts та image-level bootstrap; не зміна primary evaluation.
- `scientific-coco-v2-final-holdout/`: остаточні aggregate metrics, baselines, nested ablations, counts і paired comparisons.
- `scientific-coco-v2-development/final_freeze/`: компактна історія пошуку ваг і development aggregates; це не portable freeze record.
- `section_4_2_4_figures/`, `tau_sensitivity/`: графік weight search та окремий fixed-weight development sensitivity τ.
- `section_4_2_5_error_analysis/`, `section_4_2_5_recall_methodology_audit/`: агреговані counts/coverage/oracle. FP/TN умовні щодо локальної множини candidates ∪ positive references.
- `candidate_generation_research/`: додатковий post-hoc challenger, не заміна Proposed v2; control60 — повторно використаний піднабір, не untouched test.

CSV і графіки дозволені без переписування чисел. Повні per-record references, candidates, images та matrices не публікуються. Source/replay scripts можуть вимагати саме ці зовнішні inputs і відмовлятися від роботи без них; це очікуваний fail-closed режим.

## Три рівні відтворення

1. **Software verification:** install + synthetic tests у чистому checkout; не потребує датасетів і нейромережевих ваг.
2. **Новий inference/experiment:** офіційні ресурси, власні локальні images, models/NLP, переносимі configs і нова output directory. Загальний CLI використовує загальний pipeline. Команда `python -m vocabulary_ranking proposed-v2` і `configs/proposed_v2.portable.json` окремо забезпечують переносимий inference фінальної v2 архітектури без приватного архіву. Вони не відтворюють історичний seal.
3. **Точний історичний replay:** потребує початкового приватного архіву sealed inputs, score caches, manifests, environment і bindings. Clone цього репозиторію сам по собі його не забезпечує.

Фінальні `configs/experiment.v2.final.json` і `.sha256` містять абсолютні provenance paths та checksums. Вони збережені локально без змін і виключені з Git. Не можна відредагувати шляхи й залишити старі seal/hash. `final_evaluation.py` перевіряє фіксовані історичні hashes; `final_freeze.py` також прив'язаний до дослідницького протоколу та попередніх кешів. Публічні configs для development/tuning зберігають первинні правила, але не постачають відсутні кеші.

Попередні runbooks описують локальні workflows. Їхні команди frozen evaluation потребують історичних inputs; вони не є гарантією автономного запуску після clone. Не запускайте tuning/freeze поверх завершеного експерименту. Параметри не добираються за internal, external чи holdout outcomes.

## Дані, права та ліцензія

Raw COCO/SUN397, EFLLex/SUBTLEX-derived tables, WordNet/model weights і custom photos не включені. Отримуйте їх із описаних джерел та перевіряйте їхні умови використання. Незаповнені human annotations не подаються як виконана валідація. Ліцензію власного коду має обрати авторка; автоматично вона не додається.

## Перевірка набору

`scripts/export_publication.py --output /absolute/new/directory` копіює лише allowlisted Git-visible files, без Git index/commit/push. Наявна непорожня destination відхиляється. Тестування експорту виконується у новому venv. Залежності з `requirements/*macos-arm64-py314.lock.txt` платформні; установка за pyproject ranges не тотожна історичному runtime.

Публічний `requirements/publication-macos-arm64-py314.lock.txt` зберігає історичні dependency pins, але не editable Git-посилання на початковий каркас. Оригінальний `v2-macos-arm64-py314.lock.txt` не змінюється та залишається локально. Після встановлення dependency lock встановіть поточний checkout через `pip install --no-deps -e .`.
