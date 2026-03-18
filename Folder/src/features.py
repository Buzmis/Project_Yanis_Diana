from config import LAGS, ROLLING


def make_features(df):

    df = df.copy()

    for lag in LAGS:
        df[f"lag{lag}"] = df.groupby("unique_id")["y"].shift(lag)

    for window in ROLLING:
        df[f"rolling{window}"] = (
            df.groupby("unique_id")["y"]
            .shift(1)
            .rolling(window)
            .mean()
        )

    return df

def get_feature_names():
    return (
        [f"lag{l}" for l in LAGS] +
        [f"rolling{w}" for w in ROLLING]
    )
