# Time Series Scaling Experiment

## 📌 Описание проекта

В этом проекте исследуется влияние различных методов нормализации временных рядов на качество прогнозирования.

Сравниваются:

* классические модели (Naive, ETS, Theta)
* градиентный бустинг (CatBoost)
* нейронная модель (PatchTST)

Основная цель — понять, **влияет ли scaling (нормализация) на качество моделей** и насколько сильно.

---

## 📊 Датасет

Используется датасет **M4 (Daily)**:

* 150 временных рядов
* ежедневные значения
* фиксированный горизонт прогноза: **14**

---

## ⚙️ Методы нормализации

В проекте сравниваются модели при использовании следующих настроек:

* `none`     — без нормализации
* `standard` — StandardScaler
* `robust`   — RobustScaler
* `quantile` — QuantileTransformer

---

## 🤖 Модели

### Бейзлайны

* Naive
* Seasonal Naive
* AutoETS
* AutoTheta

### Глобальные модели

* CatBoost
* PatchTST

---

## 📏 Метрики

* MAE (Mean Absolute Error)
* sMAPE (Symmetric Mean Absolute Percentage Error)

---

## 🚀 Запуск проекта

### 1. Клонировать репозиторий

```bash
git clone <repo_url>
cd <repo>
```

### 2. Создать виртуальное окружение

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Установить зависимости

```bash
pip install -r requirements.txt
```

### 4. Запустить эксперимент

```bash
python run_experiment.py
```

---

## 💡 Выводы по работе

* Scaling почти не влияет на CatBoost
* Scaling сильно влияет на нейронные модели
* Robust / Quantile scaling могут давать лучший результат

---

## 🛠️ Используемые библиотеки

* pandas
* numpy
* scikit-learn
* catboost
* neuralforecast
* torch

---
