# Устойчивость Dreamer 4

970 эпизодов Ball-in-Cup Catch в MuJoCo. Одна пара замороженных политик BC и RL из [независимой реализации Dreamer 4](https://github.com/vijayabhaskar-ev/dreamer_v4), 10 начальных состояний на условие.

## Метрики

Основная метрика — средняя суммарная награда за эпизод, максимум 1000. Захват — доля эпизодов с положительной наградой хотя бы на одном шаге.

| Без помех | Награда | 95% ДИ | Захват |
| --- | ---: | --- | ---: |
| RL с историей | 594,4 | [347,1; 813,3] | 80% |
| RL с одним кадром | 564,4 | [376,2; 736,1] | 90% |
| BC с историей | 346,6 | [117,9; 592,0] | 50% |
| Случайная политика | 19,6 | [0,0; 58,8] | 10% |

| Нарушение | Уровни | Средняя награда RL с историей |
| --- | --- | --- |
| Задержка кадра | 40 / 80 / 160 мс | 416,8 / 303,7 / 420,3 |
| Пропуск кадра | 10 / 25 / 50% | 457,1 / 332,8 / 489,0 |
| Гауссовский шум | σ = 0,05 / 0,10 / 0,15 | 444,8 / 90,2 / 72,5 |
| Размытие | σ = 0,5 / 1 / 2 пикселя | 564,7 / 529,4 / 438,6 |
| Перекрытие кадра | 10 / 25 / 50% | 141,3 / 165,0 / 53,5 |
| Задержка команды | 40 / 80 / 160 мс | 439,1 / 288,3 / 215,4 |

После поправки Холма ни одно из 24 основных сравнений истории и прогноза не достигло уровня значимости 0,05. [Все 73 группы с метриками](results/extended/summary.json), [24 сравнения](results/extended/primary_comparisons.json), [данные по эпизодам](results/extended/episodes.csv).

**[Типичный прогноз, MP4](media/typical.mp4).** Seed 100, четыре входных кадра, 20 шагов прогноза. В ролике показаны эталон MuJoCo, прогноз и карта ошибки. Средняя абсолютная ошибка RGB — 0,0625.

![Типичный прогноз Dreamer 4: кадр MuJoCo, прогноз и карта ошибки](media/typical.gif)

## Запуск

Python 3.11, вычисления на CPU. Для рендеринга без дисплея на Debian/Ubuntu нужен `libosmesa6`. Веса занимают около 814 МБ и проверяются по SHA-256. Для установки Manim из исходников нужны Cairo, Pango и pkg-config.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/fetch_weights.py

# Короткая проверка всей сетки
python artifacts/extended/runner.py --seed-start 9000 --seeds 1 --max-steps 8 --workers 2 --output runs/smoke
python artifacts/extended/analyze.py --input runs/smoke --technical-smoke

# Основная серия
python artifacts/extended/runner.py --seeds 10 --seed-start 100 --repeats 2 --workers 3 --output runs/extended
python artifacts/extended/analyze.py --input runs/extended
```

Пересчет метрик по архиву без весов, после установки зависимостей.

```bash
python tools/unpack_results.py --output runs/archive
python artifacts/extended/analyze.py --input runs/archive
```

Пересборка типичного видео после распаковки архива и загрузки весов.

```bash
python artifacts/extended/generate_examples.py --input runs/archive
python -m manim --silent -r 960,540 --fps 15 --media_dir runs/manim \
  -o typical tools/study_manim.py TypicalGeneration
```
