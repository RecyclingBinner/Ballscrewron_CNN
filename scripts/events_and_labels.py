import pandas as pd

df = pd.read_csv("results/frame_measurements.csv")
df = df[df["nozzle_in_view"]].copy()

parts = []
for video, v in df.groupby("video"):
    v = v.sort_values("t_s").copy()
    jet = v["jet_present"].astype(int)
    v["jet_smooth"] = jet.rolling(15, center=True).median()
    change = v["jet_smooth"].diff()
    change[v["t_s"].diff() > 0.15] = 0
    v["event"] = change.map({-1: "break", 1: "restart"})
    parts.append(v)
df = pd.concat(parts)

events = df.dropna(subset=["event"])[["video", "voltage_kV", "t_s", "event"]]
events.to_csv("results/events.csv", index=False)

print(pd.crosstab(events["voltage_kV"], events["event"]))
print(events.to_string(index=False))
