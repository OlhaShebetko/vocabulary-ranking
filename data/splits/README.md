# Split manifests

Зберігайте тут manifest реального Dataset A, наприклад `dataset_a_split.json`.
Його створює `split_dataset_a` лише за відсутності файла. Metadata/fingerprint,
seed, development_fraction та всі IDs перевіряються при повторному запуску.
За зміни dataset/version/seed використовуйте новий явно названий manifest;
наявний manifest не перезаписується автоматично.

Реальні datasets ще не підключено, тому готовий науковий split не створено.
Unit-тести генерують synthetic datasets/manifests лише у тимчасових каталогах.
