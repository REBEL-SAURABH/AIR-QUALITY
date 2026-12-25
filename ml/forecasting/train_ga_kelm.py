"""Train the GA-KELM forecaster.

A genetic algorithm searches three settings on validation data: C (fit strength),
gamma (kernel width) and how strongly polluted windows are weighted.
"""

import time

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from data import MODEL_DIR, RESULT_DIR, Dataset, metrics
from forecaster import KELM, fit_sensor_stats, rbf_kernel, tabular_inputs, to_pm25, window_scale

# Rows used for training, and how many of them form the kernel
SEARCH_SAMPLES, SEARCH_CENTRES = 25000, 800
FINAL_SAMPLES, FINAL_CENTRES = 80000, 4000
POPULATION, GENERATIONS = 14, 8
# log10(C), log10(gamma), weight power
LOW, HIGH = np.array([1.0, -4.0, 0.0]), np.array([8.0, -0.5, 2.0])
MAX_CHANGE = 3.0  # limits the pull of sensor spikes on the fit


def fit(x, y, scale, genes, centres):
    """Reduced KELM: every row trains the model, but only `centres` rows form the kernel."""
    penalty, gamma, power = 1 / 10 ** genes[0], 10 ** genes[1], genes[2]
    weight = scale ** power
    weight = weight / weight.sum()
    bias = float(weight @ y)
    centre = x[:centres]

    left = np.zeros((len(centre), len(centre)))
    right = np.zeros(len(centre))
    for i in range(0, len(x), 8192):
        part = slice(i, i + 8192)
        kernel = rbf_kernel(x[part], centre, gamma)
        weighted = kernel * weight[part, None].astype(np.float32)
        left += weighted.T @ kernel
        right += weighted.T @ (y[part] - bias)

    left += penalty * rbf_kernel(centre, centre, gamma)
    left[np.diag_indices_from(left)] += 1e-9
    alpha = cho_solve(cho_factor(left, lower=True, overwrite_a=True), right)
    return alpha.astype(np.float32), gamma, bias


def kernel_output(x, centre, alpha, gamma, bias):
    return bias + np.concatenate([
        rbf_kernel(x[i:i + 8192], centre, gamma) @ alpha for i in range(0, len(x), 8192)
    ])


def genetic_search(fitness, rng):
    """Return the genes with the lowest fitness score."""
    start = time.time()
    population = rng.uniform(LOW, HIGH, (POPULATION, 3))
    scores = np.array([fitness(p) for p in population])

    for generation in range(GENERATIONS):
        def pick():
            rivals = rng.choice(POPULATION, 3, replace=False)
            return population[rivals[np.argmin(scores[rivals])]]

        children = []
        while len(children) < POPULATION - 2:
            mix = rng.random(3)
            child = mix * pick() + (1 - mix) * pick()
            mutate = rng.random(3) < 0.4
            child = child + mutate * rng.normal(0, 0.12, 3) * (HIGH - LOW)
            children.append(np.clip(child, LOW, HIGH))

        # Keep the best two unchanged, replace the rest
        elite = np.argsort(scores)[:2]
        new_scores = [fitness(c) for c in children]
        population = np.vstack([population[elite], children])
        scores = np.r_[scores[elite], new_scores]
        print(f"Generation {generation + 1}/{GENERATIONS}  best score {scores.min():.4f}  "
              f"({time.time() - start:.0f}s)", flush=True)

    return population[np.argmin(scores)]


def main():
    start = time.time()
    rng = np.random.default_rng(42)
    data = Dataset()

    train_rows = rng.permutation(data.rows("train", per_station=185))[:FINAL_SAMPLES]
    val_inputs, val_actual = data.windows(data.rows("val", per_station=45))

    stats = fit_sensor_stats(data.windows(train_rows[:15000])[0][1])
    x, y, scale = [], [], []
    for i in range(0, len(train_rows), 10000):  # in parts, to save memory
        inputs, actual = data.windows(train_rows[i:i + 10000])
        x.append(tabular_inputs(*inputs, stats))
        scale.append(window_scale(inputs[0]))
        y.append((actual - inputs[0][:, -1]) / scale[-1])
    x, scale = np.concatenate(x), np.concatenate(scale)
    y = np.clip(np.concatenate(y), -MAX_CHANGE, MAX_CHANGE)
    mean, std = x.mean(0), np.maximum(x.std(0), 1e-6)

    def prepare(values):
        return np.clip((values - mean) / std, -8, 8).astype(np.float32)

    x, x_val = prepare(x), prepare(tabular_inputs(*val_inputs, stats))
    pm_val = val_inputs[0]
    baseline = metrics(val_actual, pm_val[:, -1])
    print(f"Train {len(x)}  Validation {len(x_val)}  Last-reading baseline "
          f"RMSE {baseline['RMSE']:.3f} MAE {baseline['MAE']:.3f}")

    def predict(genes, samples, centres):
        model = fit(x[:samples], y[:samples], scale[:samples], genes, centres)
        return to_pm25(kernel_output(x_val, x[:centres], *model), pm_val), model

    def fitness(genes):
        """Average of RMSE and MAE relative to the baseline; below 1 beats it."""
        try:
            result = metrics(val_actual, predict(genes, SEARCH_SAMPLES, SEARCH_CENTRES)[0])
        except np.linalg.LinAlgError:
            return np.inf
        return (result["RMSE"] / baseline["RMSE"] + result["MAE"] / baseline["MAE"]) / 2

    best = genetic_search(fitness, rng)
    predicted, (alpha, gamma, bias) = predict(best, FINAL_SAMPLES, FINAL_CENTRES)
    result = metrics(val_actual, predicted)
    print(f"C {10 ** best[0]:.4g}  gamma {gamma:.4g}  weight power {best[2]:.2f}")
    print(f"Validation RMSE {result['RMSE']:.3f}  MAE {result['MAE']:.3f}")

    KELM({
        "x_train": x[:FINAL_CENTRES], "alpha": alpha,
        "gamma": gamma, "bias": bias, "C": 10 ** best[0], "weight_power": best[2],
        "mean": mean, "std": std,
        **{f"stats_{k}": v for k, v in stats.items()},
    }).save(MODEL_DIR / "ga_kelm_v3.npz")

    pd.DataFrame([
        {"Model": "Last reading", **baseline}, {"Model": "GA-KELM v3", **result}
    ]).to_csv(RESULT_DIR / "ga_kelm_v3_validation.csv", index=False)
    print(f"Saved ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
