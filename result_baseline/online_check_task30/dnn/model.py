from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def neural():
    estimator = TransformedTargetRegressor(
        regressor=MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                               solver="adam", max_iter=500, random_state=42),
        transformer=StandardScaler(),
    )
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)


build = neural
