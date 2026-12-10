"""Compare zero-shot foundation models against the chosen classical model. Run in Google Colab (GPU).

    !pip install timesfm chronos-forecasting statsforecast pandas pyarrow
    !git clone https://github.com/vineetverma31/metric-detective && cd metric-detective
    !python notebooks/foundation_models.py

It reads data/olist/bands.parquet (the rolling backtest of the classical models), re-forecasts the same
weeks with Chronos-Bolt and TimesFM 2.5 using only the history before each week, and prints MASE
against seasonal naive for each, so the comparison is like for like. Results are not in the README
yet because this workspace could not download model weights; run it and paste the table there.
"""
import numpy as np
import pandas as pd

bands = pd.read_parquet("data/olist/bands.parquet")
table = pd.read_parquet("data/olist/table.parquet")
metrics = ["orders", "revenue"]

daily = (table.assign(ds=table.order_purchase_timestamp.dt.normalize())
         .groupby("ds").agg(orders=("order_id", "nunique"), revenue=("payment_value", "sum")))
daily = daily.asfreq("D", fill_value=0)


def mase(y, f, sn):
    return float(np.mean(np.abs(y - f)) / np.mean(np.abs(y - sn)))


def run_chronos(history_by_cutoff):
    import torch
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cuda",
                                               torch_dtype=torch.bfloat16)
    out = {}
    for key, hist in history_by_cutoff.items():
        q, mean = pipe.predict_quantiles(torch.tensor(hist, dtype=torch.float32), prediction_length=7,
                                         quantile_levels=[0.5])
        out[key] = mean[0].float().cpu().numpy()
    return out


def run_timesfm(history_by_cutoff):
    import timesfm
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    model.compile(timesfm.ForecastConfig(max_context=512, max_horizon=7, normalize_inputs=True))
    keys = list(history_by_cutoff)
    point, _ = model.forecast(horizon=7, inputs=[history_by_cutoff[k] for k in keys])
    return {k: point[i] for i, k in enumerate(keys)}


rows = []
for m in metrics:
    b = bands[bands.metric == m]
    hist = {c: daily.loc[:c, m].to_numpy()[-512:] for c in b.cutoff.unique()}
    for name, fn in [("chronos_bolt_small", run_chronos), ("timesfm_2p5", run_timesfm)]:
        try:
            fc = fn(hist)
        except Exception as e:  # missing package or no GPU
            print(name, "skipped:", e)
            continue
        f = np.concatenate([fc[c][: (b.cutoff == c).sum()] for c in b.cutoff.unique()])
        y = b.y.to_numpy()
        sn = daily[m].shift(7).reindex(b.ds).to_numpy()
        rows.append({"metric": m, "model": name, "mase": round(mase(y, f, sn), 3),
                     "chosen_classical_mase": round(mase(y, b.yhat.to_numpy(), sn), 3)})
print(pd.DataFrame(rows).to_string(index=False))
