from statsforecast import StatsForecast
from statsforecast.models import Naive, SeasonalNaive, AutoETS, AutoTheta
from config import HORIZON as h
from metrics import smape, mae
from export import export_to_csv
from prepare_data import train_df, test_df

# Модели
models = [
    Naive(),
    SeasonalNaive(season_length=7),
    AutoETS(season_length=7),
    AutoTheta(season_length=7),
]

# Запуск
sf = StatsForecast(
    models=models,
    freq="D",
    n_jobs=-1
)

forecasts = sf.forecast(df=train_df, h=h)

forecasts["ds"] = forecasts["ds"].astype(str)
test_df["ds"] = test_df["ds"].astype(str)

merged = forecasts.copy()
merged["y"] = test_df["y"].values

models = ["Naive", "SeasonalNaive", "AutoETS", "AutoTheta"]

print("\nМетрики моделей:\n")

baseline_results = []

# Метрики
for model in models:
    m = mae(merged["y"], merged[model])
    s = smape(merged["y"], merged[model])

    print(f"{model}")
    print(f" MAE: {m:.3f}")
    print(f" sMAPE: {s:.3f}")
    print()
    baseline_results.append({
        "Model": model,
        "Scaling": "None",
        "MAE": m,
        "sMAPE": s
    })

# Сохранение CSV
export_to_csv(baseline_results, "results/baseline_results.csv")
