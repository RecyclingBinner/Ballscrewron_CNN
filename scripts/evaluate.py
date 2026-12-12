import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

files = sorted(glob.glob("results/talapas/test_predictions_holdout_*.csv"))
print("reading", len(files), "hold-out prediction files")
pred = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
log = pd.read_csv("results/training_log.csv")

pred["correct"] = pred["label"] == pred["predicted"]
accuracy = pred["correct"].mean()
baseline = pred["label"].value_counts(normalize=True).max()
print("test frames:", len(pred))
print("CNN accuracy:", round(accuracy, 3))
print("baseline accuracy (always answer the most common class):", round(baseline, 3))

matrix = pd.crosstab(pred["label"], pred["predicted"])
print(matrix)

by_class = pred.groupby("label")["correct"].agg(["mean", "size"]).round(3)
by_video = pred.groupby(["voltage_kV", "label"])["correct"].agg(["mean", "size"]).round(3)
print(by_class)
print(by_video)
by_video.to_csv("results/metrics_by_video.csv")


fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(log["epoch"], log["train_loss"], marker="o", label="train loss")
ax.plot(log["epoch"], log["test_loss"], marker="o", label="test loss")
ax.set_xlabel("epoch")
ax.set_ylabel("loss")
ax.set_xticks(log["epoch"])
ax.legend()
fig.tight_layout()
fig.savefig("results/training_curve.png", dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(3.8, 3.5))
ax.imshow(matrix.values, cmap="Blues")
ax.set_xticks(range(len(matrix.columns)))
ax.set_xticklabels(matrix.columns)
ax.set_yticks(range(len(matrix.index)))
ax.set_yticklabels(matrix.index)
ax.set_xlabel("predicted")
ax.set_ylabel("actual (measured)")
for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
        value = matrix.values[i, j]
        ax.text(j, i, str(value), ha="center", va="center",
                color="white" if value > matrix.values.max() / 2 else "black")
fig.tight_layout()
fig.savefig("results/confusion_matrix.png", dpi=200)
plt.close(fig)

for voltage, v in pred.groupby("voltage_kV"):
    v = v.sort_values("t_s")
    actual = (v["label"] == "no_jet").astype(int)
    predicted = (v["predicted"] == "no_jet").astype(int)
    fig, axes = plt.subplots(3, 1, figsize=(9, 4.5), sharex=True)
    axes[0].fill_between(v["t_s"], actual, step="mid", color="tab:red")
    axes[0].set_ylabel("actual\nno jet")
    axes[1].fill_between(v["t_s"], predicted, step="mid", color="tab:blue")
    axes[1].set_ylabel("predicted\nno jet")
    axes[2].plot(v["t_s"], v["p_no_jet"], linewidth=0.6, color="black")
    axes[2].set_ylabel("P(no jet)")
    axes[2].set_xlabel("time in video (s)")
    for ax in axes[:2]:
        ax.set_yticks([0, 1])
    axes[0].set_title(f"{voltage} kV, held-out footage")
    fig.tight_layout()
    fig.savefig(f"results/timeline_{voltage}kV.png", dpi=200)
    plt.close(fig)

print("saved figures in results/")

def break_times(v, column):
    no_jet = (v[column] == "no_jet").astype(int)
    smooth = no_jet.rolling(15, center=True).median()
    change = smooth.diff()
    change[v["t_s"].diff() > 0.15] = 0
    return v["t_s"][change == 1].tolist()

rows = []
for voltage, v in pred.groupby("voltage_kV"):
    v = v.sort_values("t_s")
    actual = break_times(v, "label")
    predicted = break_times(v, "predicted")
    for t in actual:
        nearest = min(predicted, key=lambda p: abs(p - t)) if predicted else None
        matched = nearest is not None and abs(nearest - t) <= 2
        rows.append({"voltage_kV": voltage, "actual_break_s": t,
                     "predicted_break_s": nearest if matched else None,
                     "error_s": round(nearest - t, 1) if matched else None})
    false_alarms = [p for p in predicted if all(abs(p - t) > 2 for t in actual)]
    print(voltage, "kV: actual breaks", len(actual), "| predicted breaks", len(predicted), "| false alarms", len(false_alarms))

    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(v["t_s"], v["p_no_jet"], linewidth=0.6, color="gray", label="CNN P(no jet)")
    for i, t in enumerate(actual):
        ax.axvline(t, color="tab:red", linewidth=2, label="actual break" if i == 0 else None)
    for i, t in enumerate(predicted):
        ax.axvline(t, color="tab:blue", linewidth=1.5, linestyle="--", label="predicted break" if i == 0 else None)
    ax.set_xlabel("time in video (s)")
    ax.set_ylabel("P(no jet)")
    ax.set_title(f"{voltage} kV: predicted vs actual breakage, held-out footage")
    ax.legend(loc="center left")
    fig.tight_layout()
    fig.savefig(f"results/breakage_{voltage}kV.png", dpi=200)
    plt.close(fig)

breaks = pd.DataFrame(rows)
breaks.to_csv("results/breaks_predicted_vs_actual.csv", index=False)
print(breaks.to_string(index=False))

per_video = pred.groupby("voltage_kV")["correct"].mean()
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.bar([str(v) for v in per_video.index], per_video.values, color="tab:blue")
ax.set_ylim(0, 1.05)
ax.set_xlabel("video (kV)")
ax.set_ylabel("accuracy on that video")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig("results/accuracy_by_video.png", dpi=200)
plt.close(fig)
print(per_video.round(3))
