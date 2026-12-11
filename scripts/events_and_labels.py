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

# Labels each frame with a class
df["label"] = df["jet_smooth"].map({1.0: "jet", 0.0: "no_jet"})
df = df.dropna(subset=["label"])

# pulsing check - cone area change over a 10 second interval
def rolling_cv(s):
    return s.rolling(100, center=True).std() / s.rolling(100, center=True).mean()

df["area_cv"] = df.groupby("video")["cone_area"].transform(rolling_cv)
jet_frames = df[df["label"] == "jet"]
print(jet_frames.groupby("voltage_kV")["area_cv"].describe()[["50%", "75%", "max"]].round(3))

# split: hold out the 3.7 kV video and the end of the 3.5 kV video
df["split"] = "train"
df.loc[df["voltage_kV"] == 3.7, "split"] = "test"
is35 = df["voltage_kV"] == 3.5
df.loc[is35 & (df["t_s"] >= 780), "split"] = "test"
df.loc[is35 & (df["t_s"] >= 770) & (df["t_s"] < 780), "split"] = "drop"
df = df[df["split"] != "drop"]

df.to_csv("results/labels.csv", index=False)
print(pd.crosstab([df["split"], df["voltage_kV"]], df["label"]))
