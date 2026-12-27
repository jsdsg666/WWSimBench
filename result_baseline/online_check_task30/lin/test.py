import numpy as np
from time import perf_counter


def predict(model, test, method, online=False):
    if online and (not test.index.is_monotonic_increasing or not test.index.is_unique):
        raise ValueError("Expected strictly increasing timestamps")
    batches = (test.iloc[i:i + 1].copy() for i in range(len(test))) if online else (test,)
    elapsed = 0.0
    outputs = []
    for batch in batches:
        start = perf_counter()
        values = np.asarray(model.predict(batch))
        elapsed += perf_counter() - start
        if values.shape != (len(batch),) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {method} predictions")
        outputs.append(values)
    values = np.concatenate(outputs)
    if method == "lin":
        count = model[-1].coef_.size + np.size(model[-1].intercept_)
    elif method == "dnn":
        net = model[-1].regressor_
        count = sum(a.size for a in net.coefs_ + net.intercepts_)
    else:
        count = model.parameter_count_
    # Keep float32 tree estimates exact when CSV readers parse them as doubles.
    return values.astype(float, copy=False), dict(status="success", IT=elapsed, MPC=int(count))


if __name__ == "__main__":
    from pathlib import Path
    from threadpoolctl import threadpool_limits
    from model import build
    from train import fit, load_split

    # For snapshots outside the checkout, launch this script from the repository root.
    root = next((p for p in Path(__file__).resolve().parents if (p / 'task/dataset/task30/nontest.csv').is_file()), Path.cwd())
    with threadpool_limits(limits=1):
        model = build()
        fit(model, load_split(root / 'task/dataset/task30/nontest.csv', ['row_id', 'Temperature_in', 'pH_in', 'COD_in', 'BOD5_in', 'TN_in', 'TP_in', 'TSS_in', 'TN_out_lag1', 'TN_in_lag1', 'TN_out_lag2', 'TN_in_lag2', 'TN_out_lag3', 'TN_in_lag3', 'TN_out_lag4', 'TN_in_lag4', 'TN_out_lag5', 'TN_in_lag5', 'TN_out_lag6', 'TN_in_lag6', 'TN_out_lag7', 'TN_in_lag7', 'TN_out_lag8', 'TN_in_lag8', 'TN_out_lag9', 'TN_in_lag9', 'TN_out_lag10', 'TN_in_lag10', 'TN_out_avg10', 'TN_out']), 'TN_out')
        test = load_split(root / 'task/dataset/task30/test.csv', ['row_id', 'Temperature_in', 'pH_in', 'COD_in', 'BOD5_in', 'TN_in', 'TP_in', 'TSS_in', 'TN_out_lag1', 'TN_in_lag1', 'TN_out_lag2', 'TN_in_lag2', 'TN_out_lag3', 'TN_in_lag3', 'TN_out_lag4', 'TN_in_lag4', 'TN_out_lag5', 'TN_in_lag5', 'TN_out_lag6', 'TN_in_lag6', 'TN_out_lag7', 'TN_in_lag7', 'TN_out_lag8', 'TN_in_lag8', 'TN_out_lag9', 'TN_in_lag9', 'TN_out_lag10', 'TN_in_lag10', 'TN_out_avg10'])
        values, measurements = predict(model, test, "lin", online=True)
    print(test.assign(prediction=values)[["prediction"]].to_csv(lineterminator="\n"), end="")
