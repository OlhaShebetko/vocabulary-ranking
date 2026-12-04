# Розбиття Dataset A

Фактичний grouped split COCO val2017: 4000 development і 1000 internal-test зображень, seed 42. Відповідно 12000 і 3000 записів A2/B1/B2. Усі варіанти одного зображення залишаються разом.

Runtime `dataset_a_split.json` створює `split_dataset_a` лише за відсутності файла. Metadata/fingerprint, seed, development_fraction та IDs перевіряються при повторному запуску; manifest не перезаписується автоматично. За нового dataset/version/seed використовуйте новий manifest.

Точний опублікований перелік зображень і partition збережено в `../manifests/coco_val2017_images.csv`. Це компактний snapshot складу, не заміна runtime split manifest із його fingerprint. Сам історичний `dataset_a_split.json` зберігається в локальному архіві незмінним.

Тести створюють synthetic datasets/manifests у тимчасових каталогах. Test partitions не дозволені для tuning.
