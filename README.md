# Avito Search Ranking (NDCG@10)

## Структура
- `src/config.py` — пути и константы
- `src/metrics.py` — расчёт NDCG@10 по выдачам с `target > 0` и тай-брейком по `item_id`
- `src/features.py` — признаки текста, выдачи, цены/возраста и 7-дневной истории пользователя
- `src/train_fast.py` — кэширование признаков и обучение `LGBMRanker` (`lambdarank`) на `GroupKFold`
- `src/predict_lgb.py` — инференс, валидация `submission.csv` и упаковка через `pack_submission.py`
- `notebooks/01_eda_and_experiments.ipynb` — EDA, сравнение экспериментов и контроль артефактов

## Запуск
```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

```bash
python -m src.train_fast --model lgb --splits 3 --iterations 700
python -m src.predict_lgb --splits 3
```


## Результаты
- 3-fold `GroupKFold` OOF `NDCG@10`: **0.289094** (ориентир из условия: `0.28773131`)
- Проверка на платформе (`submission-top10.txt`): **NDCG@10 = 0.27299555** (выдач: `10466`)

## Оптимизации и ускорение
- `location_id` вынесен из `cat_features` в частотный признак (`location_freq`), чтобы снять узкое место по высокой кардинальности на CPU.
- Добавлено кэширование признаков в `data/processed/` для повторных запусков без пересчёта сырых таблиц.
- Финальный пайплайн переведён на `LGBMRanker` (`src/train_fast.py` и `src/predict_lgb.py`); ранняя ветка `CatBoost` (`train.py` / `predict.py`) в итоговый сабмишен не вошла.


## Данные
Положите входные файлы задачи в `data/raw/`:
- `train.csv.gz`
- `test.csv.gz`
- `sample_submission.csv`
- `pack_submission.py`

## Выходные файлы
- `data/processed/` — кэш признаков (`train_feat.pkl`, `test_feat.pkl`, создаётся автоматически)
- `outputs/models/` — сохранённые модели фолдов
- `outputs/submission.csv` — предсказания
- `outputs/submission-top10.txt` — итоговый файл для проверки на платформе