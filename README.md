# Классификация интентов: BERT-эмбеддинги + ANN-индекс (faiss HNSW)

![О чём спрашивает пользователь?](docs/cover.png)

Учебное задание (лекция 14): классификатор коротких текстов с большим числом маленьких классов на
[Russian Intents Dataset (Kaggle)](https://www.kaggle.com/datasets/constantinwerner/qa-intents-dataset-university-domain).
Вопрос кодируется энкодером из Hugging Face Transformers, векторы обучающих вопросов лежат в
приближённом векторном индексе (faiss `IndexHNSWFlat`), класс определяется по ближайшим соседям.

## Результат

Итоговая модель: `intfloat/multilingual-e5-base` (mean pooling, префикс `query: `) + HNSW (M=32, efSearch=64) +
взвешенное голосование top-50 соседей с температурой 0.01. Правило и модель выбраны на 5-fold CV по train,
тест (883 вопроса) использован один раз.

| вариант | macro-F1 test [95% ДИ] | accuracy test [95% ДИ] | accuracy без дефектных классов* |
|---|---|---|---|
| самый частый класс | 0.001 | 0.084 | — |
| TF-IDF (символьные n-граммы) + kNN | 0.921 [0.902; 0.931] | 0.923 [0.906; 0.939] | 0.964 |
| rubert-tiny2 + kNN | 0.898 [0.876; 0.917] | 0.923 [0.904; 0.939] | 0.966 |
| paraphrase-xlm-r-multilingual-v1 + kNN (модель из лекции) | 0.890 [0.856; 0.901] | 0.896 [0.875; 0.915] | 0.934 |
| paraphrase-multilingual-MiniLM-L12-v2 + kNN | 0.928 [0.907; 0.940] | 0.933 [0.916; 0.948] | 0.974 |
| **multilingual-e5-base + kNN (итог)** | **0.942 [0.929; 0.952]** | **0.947 [0.932; 0.959]** | **0.988** |
| multilingual-e5-base + логистическая регрессия (не kNN, ориентир) | 0.943 [0.930; 0.953] | 0.949 [0.934; 0.962] | 0.994 |

\* В train 6 классов «институтов» (`loc_lawinstitute`, `loc_histinstitute`, `loc_philologyinstitute`,
`loc_termophysinstitute`, `loc_chiminstitute`, `loc_automationelectrometryinstitute`) содержат одни и те же фразы
про институт автоматики и электрометрии (90–97% общих текстов) — это ошибка датасета, такие классы различить нельзя.
На их 40 тестовых вопросах accuracy = 0.075; на остальных 843 — 0.988. Дефект находится автоматически
(`intents_ann.data.overlapping_classes`, только по train).

Другие выводы:
* **Правило решения.** Взвешенное голосование с малой температурой лучше top-1 (0.946 vs 0.943 macro-F1 на CV) и
  заметно лучше голосования большинством (при k=20 — 0.897): соседи из больших классов «перекрикивают» маленькие.
  Центроид класса хуже kNN (0.913): один интент — много разных формулировок.
* **ANN vs точный поиск.** HNSW при efSearch=64 находит 99.9% точных top-10 соседей и в ~10 раз быстрее
  `IndexFlatIP`; предсказания совпадают с точным поиском на всех вопросах вне дефектных классов
  (6 расхождений — «ничьи» между одинаковыми текстами с разными метками).
* **Скорость.** Узкое место — трансформер (~12 мс на вопрос на 4 ядрах CPU), поиск — десятки микросекунд.
* **Порог уверенности.** При пороге 0.6 бот отвечает сам на 93.8% вопросов с точностью 99.6%, остальные — оператору.

Подробно (данные, протокол, анализ ошибок, ограничения): [`notebooks/intent_knn_ann.ipynb`](notebooks/intent_knn_ann.ipynb).

## Структура

```
data/                   датасет (скачивается скриптом, в git не хранится)
src/intents_ann/
    data.py             загрузка, нормализация, дедупликация, поиск неразличимых классов
    embeddings.py       энкодеры HF (mean/CLS pooling, префиксы E5), кеш эмбеддингов
    index.py            VectorIndex: faiss HNSW (ANN) и Flat (точный), recall@k
    classifier.py       правила top1 / vote / weighted, IntentClassifier (fit/predict/explain/save/load)
    evaluation.py       метрики, бутстрэп-ДИ, кривая «покрытие–точность»
    plots.py            графики отчёта
scripts/
    download_data.sh    скачать датасет с Kaggle
    run_experiments.py  CV + тест + ANN vs exact + анализ ошибок -> reports/
notebooks/intent_knn_ann.ipynb   демонстрация метода и разбор результатов
reports/                таблицы (csv) и графики (png) экспериментов
tests/test_core.py      pytest: инварианты данных, правила kNN, индекс, метрики
```

## Запуск

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
bash scripts/download_data.sh
python scripts/run_experiments.py      # ~25 мин на 4 CPU при первом запуске (кодирование 4 моделями), далее ~8 мин
pytest -q
jupyter nbconvert --to notebook --execute --inplace notebooks/intent_knn_ann.ipynb
```

Использование в коде:

```python
from intents_ann.classifier import IntentClassifier
from intents_ann.data import load_dataset
from intents_ann.embeddings import ENCODERS

train, test = load_dataset("data")
clf = IntentClassifier(ENCODERS["multilingual-e5-base"], strategy="weighted", k=50, temperature=0.01)
clf.fit(train.text.tolist(), train.label.tolist())
clf.predict(["где расписание группы 20121 на завтра"], threshold=0.6)  # None -> передать оператору
clf.explain("как взять академ")  # ближайшие обучающие вопросы
clf.save("artifacts/model")
```

Окружение проверено: Python 3.13, CPU, версии — в `requirements.txt`; seed = 42.

## Ограничения

* Тест маленький (883 вопроса, у большинства классов 1–7 примеров) — отсюда ширина ДИ ~2 п.п.
* 13% тестовых вопросов дословно есть в train; метрика на остальных — столбец `accuracy_unseen` в `reports/test_results.csv`.
* Энкодеры не дообучались; дообучение на парах из train (contrastive / SetFit) — следующий шаг.
* nmslib (библиотека из лекции) проверен в ноутбуке на тех же векторах: recall@10 = 0.996, accuracy = 0.946 —
  практически как faiss; основным выбран faiss (быстрее строит индекс, точный и приближённые индексы в одном API).

## Источники

* Датасет: https://www.kaggle.com/datasets/constantinwerner/qa-intents-dataset-university-domain
* Faiss: https://github.com/facebookresearch/faiss/wiki/Faiss-indexes ; Douze et al., *The Faiss library*, 2024, https://arxiv.org/abs/2401.08281
* Энкодеры: https://huggingface.co/intfloat/multilingual-e5-base , https://huggingface.co/cointegrated/rubert-tiny2 ,
  https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
* Русскоязычные бенчмарки эмбеддингов (ruMTEB): https://arxiv.org/abs/2408.12503
