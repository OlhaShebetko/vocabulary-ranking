# Vocabulary Ranking

Архітектурний каркас прототипу магістерської роботи «Метод багатокритеріального ранжування англомовної лексики на основі аналізу об’єктів і контексту зображень засобами глибокого навчання».

## Структура

```text
src/vocabulary_ranking/
    config.py        # CEFR, K, ваги й завантаження JSON
    models/          # dataclass-моделі предметної області
    vision/          # контракти preprocessing та object detection
    context/         # контракт аналізу сцени
    vocabulary/      # контракт генерації унікальних кандидатів
    criteria/        # контракти окремого критерію та scorer
    ranking/         # нормалізація та зважена агрегація
    pipeline/        # оркестрація через dependency injection
    evaluation/      # контракт офлайн-оцінювання
    utils/           # місце для майбутніх спільних утиліт
configs/weights.json
scripts/check_config.py
tests/
data/
```

Використано стандартний src-layout з іменованим пакетом `vocabulary_ranking`: це запобігає імпорту пакета під загальною назвою `src`. Runtime-залежностей немає; pytest потрібен лише для розробки. Python ≥ 3.10.

## Запуск

З кореня репозиторію:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
python scripts/check_config.py configs/weights.json
```

## Контракти й алгоритм

`VocabularyRankingPipeline.run(image, RankingConfig(target_level="B1", k=10))` виконує preprocessing → detection → context → candidates → raw criterion scores → normalization → weighted sum → descending sort → TOP-K. Для запуску потрібно передати реалізації шести залежностей у конструктор pipeline. ML-адаптери та демонстраційний аналіз зображення ще не реалізовано; тести використовують локальні fake-компоненти.

Моделі: `DetectedObject`, `SceneContext`, `VocabularyCandidate`, `CriterionScores`, `RankedWord`. Bounding box має формат `(x_min, y_min, x_max, y_max)` у нормованих координатах [0, 1]; `area_ratio` є часткою площі зображення. Caption необов’язковий. Метадані кандидатів довільні; sources зберігають походження слова.

Scorer повертає сирі значення п’яти критеріїв. Normalizer окремо переводить їх у `CriterionScores` з [0, 1], зберігаючи порядок і кількість рядків. Початковий `UnitIntervalNormalizer` лише перевіряє вже калібровані значення. Масштабування сирих значень слід додати разом із конкретними критеріями; воно не виконується автоматично.

```text
R(w) = 0.25·visual + 0.25·semantic + 0.20·cefr
     + 0.15·educational + 0.15·context
```

Ваги скінченні, невід’ємні, їхня сума дорівнює 1 з абсолютною похибкою 1e-9. CEFR обмежено A1–C2, K — додатне ціле число. При рівних рейтингах слова впорядковуються за алфавітом. Якщо кандидатів менше K, повертаються всі; порожній список кандидатів дає порожній результат. Генератор відповідає за унікальність слів та об’єднання sources. Зважений результат обмежено [0, 1] для захисту від похибки округлення.

## Наступний етап

Після погодження: реалізувати генератор кандидатів на контрольованих об’єктах і контекстах, базовий словник CEFR та незалежні критерії з явними правилами нормалізації. Потім підключати vision/context ML-адаптери та офлайн-метрики. API, frontend, база даних і web framework не входять у цей каркас.
