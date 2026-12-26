"""Train the BI-LSTM forecaster and keep the epoch that does best on validation."""

import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from bilstm_model import BiLSTM, to_forecaster
from data import MODEL_DIR, RESULT_DIR, Dataset, metrics
from forecaster import fit_sensor_stats, sequence_inputs, window_scale

BATCH_SIZE = 512
MAX_CHANGE = 3.0  # limits the pull of sensor spikes on the fit
PATIENCE = 4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--per-station", type=int, default=350)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--power", type=float, default=1.0, help="weight on polluted windows")
    parser.add_argument("--beta", type=float, default=0.3, help="where the loss turns linear")
    parser.add_argument("--name", default="bilstm_v3")
    args = parser.parse_args()

    torch.manual_seed(42)
    start = time.time()
    data = Dataset()

    stats = fit_sensor_stats(data.windows(data.rows("train", per_station=40, seed=1))[0][1])
    val_inputs, val_actual = data.windows(data.rows("val", per_station=45))
    baseline = metrics(val_actual, val_inputs[0][:, -1])
    print(f"Validation {len(val_actual)}  Last-reading baseline "
          f"RMSE {baseline['RMSE']:.3f} MAE {baseline['MAE']:.3f}")

    channels = sequence_inputs(*(a[:1] for a in val_inputs), stats).shape[-1]
    config = {"input_size": channels, "hidden_size": args.hidden}
    model = BiLSTM(**config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = len(data.rows("train", args.per_station)) // BATCH_SIZE
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=steps * args.epochs, pct_start=0.15
    )

    best_score, best_state, best_result, stale = np.inf, None, None, 0

    for epoch in range(args.epochs):
        # A fresh random sample every epoch covers far more of the data
        rows = data.rows("train", args.per_station, seed=100 + epoch)
        rows = np.random.default_rng(epoch).permutation(rows)
        model.train()
        total = 0.0

        for step in range(steps):
            # Sorted rows read faster from disk
            batch = np.sort(rows[step * BATCH_SIZE:(step + 1) * BATCH_SIZE])
            inputs, actual = data.windows(batch)
            scale = window_scale(inputs[0])
            y = np.clip((actual - inputs[0][:, -1]) / scale, -MAX_CHANGE, MAX_CHANGE)
            weight = torch.tensor((scale / 60) ** args.power, dtype=torch.float32)

            output = model(torch.from_numpy(sequence_inputs(*inputs, stats)))
            loss = F.smooth_l1_loss(
                output, torch.tensor(y, dtype=torch.float32), beta=args.beta, reduction="none"
            )
            loss = (loss * weight).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item()

        result = metrics(val_actual, to_forecaster(model.state_dict(), stats).predict(*val_inputs))
        score = (result["RMSE"] / baseline["RMSE"] + result["MAE"] / baseline["MAE"]) / 2
        print(f"Epoch {epoch + 1}/{args.epochs}  loss {total / steps:.5f}  "
              f"val RMSE {result['RMSE']:.3f}  MAE {result['MAE']:.3f}  "
              f"score {score:.4f}  ({time.time() - start:.0f}s)", flush=True)

        if score < best_score:
            best_score, best_result, stale = score, result, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= PATIENCE:
                print("Stopping early: no improvement")
                break

    model.load_state_dict(best_state)
    to_forecaster(model.state_dict(), stats).save(MODEL_DIR / f"{args.name}.npz")
    pd.DataFrame([
        {"Model": "Last reading", **baseline}, {"Model": "BI-LSTM v3", **best_result}
    ]).to_csv(RESULT_DIR / f"{args.name}_validation.csv", index=False)
    print(f"Best validation RMSE {best_result['RMSE']:.3f}  MAE {best_result['MAE']:.3f}")


if __name__ == "__main__":
    main()
