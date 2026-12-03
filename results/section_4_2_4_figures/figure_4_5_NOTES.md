# Рисунок 4.5

Відображено лише 680 записів phase=final_training_refit, fold=all_development: trial 0–679, seed 42–46 (136 записів на seed). Поле training_ndcg — цільова метрика на всіх 4000 development зображеннях / 12000 CEFR-записах. Інші 6800 fold-level записів не використовувалися. Номери trial у CSV глобальні для цієї фази, тому перезапуск нумерації не потрібний.

Початковий trial 0 (equal weights): 0.39104597015323633. Вибраний seed=45, trial=475: 0.4243944835700093; exact weights збігаються з configs/experiment.v2.final.json. Це також глобальний максимум серед саме цих 680 випробувань (не твердження про безперервний глобальний оптимум). Seed вибирали згідно з inner-validation/modal procedure; фінальний рядок не підбирали за blind holdout.

Число 0.4243944835700093 у цьому CSV є full-development training score. Збережене final_development_metrics.csv містить чисельно таке саме OOF NDCG, але це окрема процедура/тип оцінювання; його не слід називати OOF на графіку пошуку. Накопичений максимум не є validation learning curve. Падіння окремих trial scores очікуване для Dirichlet/random simplex search; вони не є погіршенням вже вибраного incumbent.

Науковий висновок: пошук підвищив найкраще знайдене development NDCG@5 від 0.391046 до 0.424394 та досяг плато накопиченого максимуму після trial 475. Це демонструє перебіг скінченного пошуку за незмінної архітектури, а не доводить глобальну оптимальність або узагальнення на тестових даних.

Відтворення: `.venv-v2/bin/python results/section_4_2_4_figures/plot_weight_optimization.py`. Перевірено phase/fold/count/trial uniqueness, finite bounded scores, exact frozen weights та незмінний SHA-256 вихідного CSV. Моделі не запускалися.
