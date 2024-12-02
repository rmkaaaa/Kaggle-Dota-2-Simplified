# Dota 2 Simplified

[Data / Данные](https://www.kaggle.com/competitions/dota-2-simplified-cs-677-o-2/data)

How much do hero picks add to match statistics?

Что добавляет выбор героев к статистике матча?

All results are local. Nothing was submitted to a competition.

Все результаты получены локально. Заявки на соревнования не отправлялись.

[Notebook / Ноутбук](study.ipynb) · [Results / Результаты](trials.json)

## Holdout / Проверка · ROC AUC 0.838850

The linear model won validation. The no_heroes trial scored 0.8167. In-game statistics are available, so this is a live match prediction. No template was included. Output uses ID and radiant_win.

Линейная модель выиграла на валидации. Вариант no_heroes получил 0,8167. Прогноз использует статистику уже начавшейся игры. В архиве нет шаблона. Столбцы результата — ID и radiant_win.

| Validation / Валидация | ROC AUC |
| --- | ---: |
| baseline | 0.500000 |
| linear | 0.843908 |
| only_gold | 0.803838 |
| tree4 | 0.808306 |
| tree8 | 0.799666 |
| tree14 | 0.774848 |
| extra | 0.822791 |
| small | 0.827544 |
| medium | 0.832735 |
| wide | 0.832635 |
| slow | 0.834134 |
| no_heroes | 0.816665 |
| pair | 0.834172 |
| three | 0.833317 |

## Reproduce / Повторить

Put the source files in `data/` and run from the repository root with Python 3.12. Outputs stay in `output/`.

Поместите исходные файлы в `data/` и выполните команды из корня проекта с Python 3.12. Результаты сохраняются в `output/`.

```bash
python -m pip install -r requirements.txt
python check_inputs.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py
python check_output.py
python -m unittest
diff trials.json output/trials.json
```

Git author and committer dates were reconstructed retrospectively to reflect a 2024 study schedule.
