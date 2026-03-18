from sklearn.preprocessing import (
    StandardScaler,
    RobustScaler,
    QuantileTransformer,
    PowerTransformer
)

scalers = {
    "none": None,
    "standard": StandardScaler(),
    "robust": RobustScaler(),
    "quantile": QuantileTransformer(output_distribution="normal", n_quantiles=90),
    "power": PowerTransformer(method="yeo-johnson", standardize=True)
}
