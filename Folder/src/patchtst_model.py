import pandas as pd
from neuralforecast import NeuralForecast
from neuralforecast.models import PatchTST
from scalers import scalers
from config import HORIZON as h
import warnings
import logging
from metrics import smape, mae
from export import export_to_csv
from prepare_data import train_df, test_df

# Отключение логов
warnings.filterwarnings("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)

# Приведение типов
for df in [train_df, test_df]:
    df['unique_id'] = df['unique_id'].astype(str)
    df["ds"] = pd.to_datetime(df["ds"], unit="D")

patch_results = []

print("\nPatchTST (Local Global Scaling - Per Series):")

for scaler, scaler_instance in scalers.items():
    train = train_df.copy()
    test_identity = test_df.copy()
    
    y_scalers = {}
    
    # Скейлинг
    if scaler_instance is not None:
        scaled_parts = []
        for uid in train["unique_id"].unique():
            part = train[train["unique_id"] == uid].copy()
            sc_y = scaler_instance.__class__(**scaler_instance.get_params())
                        
            part[["y"]] = sc_y.fit_transform(part[["y"]])
            y_scalers[uid] = sc_y
            scaled_parts.append(part)
        train = pd.concat(scaled_parts)

    # Инициализация модели
    model_patch = PatchTST(
        h=h,
        input_size=100,
        max_steps=200,       
        learning_rate=1e-4,
        
        revin=False,
        enable_progress_bar=False,
        random_seed=1
    )

    nf = NeuralForecast(models=[model_patch], freq="D")
    nf.fit(df=train)
    
    forecasts = nf.predict().reset_index()
    forecasts['unique_id'] = forecasts['unique_id'].astype(str)

    # Обратное преобразование
    if scaler_instance is not None:
        unscaled_parts = []
        for uid in forecasts["unique_id"].unique():
            part = forecasts[forecasts["unique_id"] == uid].copy()
            sc_y = y_scalers[uid]
            
            part["PatchTST"] = sc_y.inverse_transform(part[["PatchTST"]].values).ravel()
            
            unscaled_parts.append(part)
        forecasts = pd.concat(unscaled_parts)

    # Метрики
    res = forecasts.merge(test_df[['unique_id', 'ds', 'y']], on=['unique_id', 'ds'], how='inner')
    res = res.dropna()

    m = mae(res["y"], res["PatchTST"])
    s = smape(res["y"], res["PatchTST"])
    print(f"\nScaling: {scaler}")
    print(f"MAE: {m:.3f}")
    print(f"sMAPE: {s:.3f}")
    
    patch_results.append({
        "Model": "PatchTST",
        "Scaling": scaler,
        "MAE": m,
        "sMAPE": s})

# Сохранение CSV
export_to_csv(patch_results, "results/patch_results.csv")
