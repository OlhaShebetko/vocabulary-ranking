# Технічні межі відтворення

## Переносимий inference та historical sealed replay

`python -m vocabulary_ranking proposed-v2` запускає фінальну композицію методу через `v2/portable.py`: незмінний v1 candidate generator, v2 criterion-context, identity normalization, фінальні ваги й τ. Для цього не потрібні приватні експериментальні кеші або попередні результати. Ресурсні шляхи можна перевизначати; наукові параметри й lexical checksums перевіряються. Невідповідність завершує запуск помилкою, а не запускає підбір параметрів.

Це не historical sealed replay. Оригінальні `configs/experiment.v2.final.json` та `.sha256` прив’язані до початкових manifests, resources, code/runtime hashes і локальних bindings; вони залишаються в локальному архіві без редагування. `scripts/evaluate_v2_final.py` та `scripts/verify_v2_final.py` зберігають ці перевірки. Сам clone не постачає приватного архіву й не дає підстав заявляти про повторення завершеного історичного експерименту. Не можна замінити sealed JSON переносимим JSON і залишити старий seal.

Загальний CLI без підкоманди `proposed-v2` використовує загальний pipeline; назва ranking strategy `proposed` сама по собі не активує фінальну v2 композицію.

## Дані та результати

Опубліковані `data/manifests/` містять похідні переліки ідентичності зображень і розбиття, але не є заміною runtime dataset JSON або sealed manifests. Після повторної підготовки перевіряйте відповідність цих переліків, hashes і розбиття; не припускайте автоматичної тотожності історичному архіву.

У `results/` залишено компактні остаточні таблиці, без переписування чисел:

- `scientific-coco-v2-final-holdout/`: фінальні Proposed/baseline/ablation metrics, paired comparison та статистика кандидатів/еталонів.
- `scientific-coco-v2-development/final_freeze/final_development_metrics.csv`: збережене development-зведення; його phase-label не підміняє provenance процедури.
- `table_4_6_audit/table_4_6_v2.csv`: COCO val2017 development/internal для фінальної конфігурації.
- `table_4_7_audit/`: ретроспективно відновлені SUN397 v2 metrics і розподіл за CEFR.
- `sun397_gold_coverage_audit/`: full/non-empty gold та CEFR-зведення; це окремий аналіз складу вибірки.
- `section_4_2_5_error_analysis/`: coverage, локальна матриця та oracle Recall@5; FP/TN умовні щодо candidates ∪ positive references.
- `tau_sensitivity/tau_sensitivity.csv`: окремий fixed-weight development sensitivity analysis, не зміна final τ.

Імена історичних каталогів таблиць збережено для простежуваності. Скрипти ретроспективних аудитів, альтернативні генератори, проміжні search histories і дубльовані графіки не потрібні для штатного inference та винесені з публікаційного набору. Повний `src/` і його автоматизовані тести залишено. Окремі research CLI залишено, оскільки їх використовують тести та засоби перевірки протоколу.

## Середовище та права

Платформний publication lock перевірено на macOS ARM64 / Python 3.14 / CPU. GPU й інші платформи не гарантують побітового числового збігу. Моделі та NLP-ресурси мають pinned revisions; версії середовища й результати нового запуску слід зберігати окремо.

Фото, raw datasets, великі анотації, pretrained weights і корпуси не поширюються разом із кодом. Умови кожного зовнішнього джерела перевіряються окремо. Ліцензію власного коду не додано.
