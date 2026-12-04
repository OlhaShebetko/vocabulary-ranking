# Налаштування параметрів Proposed v2

Налаштування дозволено лише на початковій development-частині Dataset A. Internal test, SUN397 і фінальний blind holdout не використовуються для вибору параметрів. API перевіряють dataset role/split до обчислень.

`v2/tuning.py` реалізує вкладену груповану процедуру: п’ять зовнішніх folds, внутрішній holdout усередині кожної training-частини. Усі A2/B1/B2 варіанти одного зображення залишаються в одній групі. Seed розбиття — 42. Банки ваг містять anchors, full/sparse Dirichlet vectors; невід’ємні ваги сумуються до одиниці. Оптимізується macro NDCG@5. Точні training ties розв’язуються порядком trial, selection ties — порядком seed.

```bash
python scripts/compare_v2_development.py --help
python scripts/tune_v2_development.py --config configs/experiment.v2.tuning.json
```

Ці research-процедури не є заміною переносимого inference. Вони потребують описаних у конфігураціях development-only evidence/cache bindings і відхиляють відсутні чи несумісні дані. Кешовані score matrices та evidence не входять до Git. Не запускайте ці команди поверх завершених результатів і не використовуйте test data для заповнення відсутніх development inputs.

`v2/final_freeze.py` фіксує наукову композицію, виконує ваговий пошук на development, використовує модальний inner-selected seed (ранній seed розв’язує нічию) і зберігає sealed configuration. Це дослідницька процедура з початковими bindings, не команда для запуску довільного зображення після clone.

```bash
python scripts/freeze_v2_final.py --config configs/experiment.v2.final-selection.json
python scripts/verify_v2_final.py --help
```

Параметр τ належить count-компоненті Visual `n/(n+τ)`. Аналіз τ проводився окремо, із незмінними final weights; це не спільна оптимізація τ та ваг. У фінальному Proposed v2 збережено τ = 2, Educational = Context = 0. Таблиця `results/tau_sensitivity/tau_sensitivity.csv` не змінює цих параметрів.

Для нового inference застосовуйте `python -m vocabulary_ranking proposed-v2`; для historical sealed replay потрібен початковий архів, як зазначено в [PUBLICATION.md](PUBLICATION.md).
