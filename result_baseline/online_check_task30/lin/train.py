import numpy as np
import pandas as pd


def load_split(path, columns=None):
    keys = ["DateSerial", "Stage"]
    if columns and set(keys).issubset(columns):
        # The reference header uses a virtual row_id. Both physical keys are predictors.
        names = columns[1:]
        frame = pd.read_csv(path, usecols=names, float_precision="round_trip")[names]
        if frame[keys].isna().any().any() or not (frame["Coliform_inf"] > 0).all():
            raise ValueError(f"Missing stage identifier or invalid Coliform_inf in {path}")
        frame.index = pd.MultiIndex.from_frame(frame[keys].astype(str))
        frame["Coliform_inf"] = np.log(frame["Coliform_inf"])
        return frame
    return pd.read_csv(path, index_col="row_id", dtype={"row_id": str},
                       float_precision="round_trip", usecols=columns)


def fit(model, train, target="target"):
    x, y = train.drop(columns=target), train[target]
    columns = dict(input_columns=list(x.columns), target_column=y.name)
    model.fit(x, y)
    return columns
