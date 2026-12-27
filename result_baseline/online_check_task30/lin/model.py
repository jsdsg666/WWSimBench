from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def linear():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression(n_jobs=1))


build = linear
