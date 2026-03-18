from datasetsforecast.m4 import M4
import pandas as pd

from config import N_SERIES, HORIZON
from features import make_features

def load_dataset():
    df, *_ = M4.load(directory="data", group="Daily")

    # Взять часть рядов
    series_ids = df["unique_id"].unique()[:N_SERIES]
    df = df[df["unique_id"].isin(series_ids)]

    # Сгенерировать признаки
    df = make_features(df)
    df = df.dropna()

    train_list = []
    test_list = []

    for uid in df["unique_id"].unique():
        series = df[df["unique_id"] == uid]

        train_list.append(series.iloc[:-HORIZON])
        test_list.append(series.iloc[-HORIZON:])

    train_df = pd.concat(train_list)
    test_df = pd.concat(test_list)

    return train_df, test_df

train_df, test_df = load_dataset()
