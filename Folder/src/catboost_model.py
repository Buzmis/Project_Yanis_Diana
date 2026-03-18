import pandas as pd
import numpy as np

from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error
from scalers import scalers

from features import get_feature_names
from metrics import smape, mae
from export import export_to_csv
from prepare_data import train_df, test_df

features = get_feature_names()

x_train = train_df[features]
y_train = train_df["y"]

x_test = test_df[features]
y_test = test_df["y"]

catboost_results = []

print("\nCatBoost:")

for scaler, scaler_class in scalers.items():
    
    train = train_df.copy()
    test = test_df.copy()
    
    y_scalers = {}
    x_scalers = {}
    
    # Локальный скейлинг
    if scaler_class is not None:
        scaled_train_parts = []
        for uid in train["unique_id"].unique():
            part = train[train["unique_id"] == uid].copy()
            
            # Отдельные скейлеры для x и y
            sc_x = scaler_class.__class__(**scaler_class.get_params())
            sc_y = scaler_class.__class__(**scaler_class.get_params())
            
            part[features] = sc_x.fit_transform(part[features])
            part[["y"]] = sc_y.fit_transform(part[["y"]])
            
            x_scalers[uid] = sc_x
            y_scalers[uid] = sc_y
            scaled_train_parts.append(part)
            
        train = pd.concat(scaled_train_parts)
        
        scaled_test_parts = []
        for uid in test["unique_id"].unique():
            part = test[test["unique_id"] == uid].copy()
            
            part[features] = x_scalers[uid].transform(part[features])
            part[["y"]] = y_scalers[uid].transform(part[["y"]])
            
            scaled_test_parts.append(part)
            
        test = pd.concat(scaled_test_parts)

    # Подготовка данных
    x_train = train[features]
    y_train = train["y"]
    x_test = test[features]
    
    y_test_true = test_df["y"].values 

    model = CatBoostRegressor(
        iterations=100,
        verbose=False,
        random_seed=1
    )
    
    model.fit(x_train, y_train)
    preds = model.predict(x_test)
    
    test["y"] = preds
    
    # Обратное преобразование
    if scaler_class is not None:
        unscaled_preds_parts = []
        for uid in test["unique_id"].unique():
            part = test[test["unique_id"] == uid].copy()
            
            part[["y"]] = y_scalers[uid].inverse_transform(part[["y"]])
            unscaled_preds_parts.append(part)
            
        test = pd.concat(unscaled_preds_parts)
    
    final_preds = test["y"].values

    # Метрики
    m = mae(y_test_true, final_preds)
    s = smape(y_test_true, final_preds)

    print(f"\nScaling: {scaler}")
    print("MAE:", round(m, 3))
    print("sMAPE:", round(s, 3))

    catboost_results.append({
        "Model": "CatBoost",
        "Scaling": scaler,
        "MAE": m,
        "sMAPE": s
    })

# Сохранение CSV
export_to_csv(catboost_results, "results/catboost_results.csv")
