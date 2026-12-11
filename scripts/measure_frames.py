import glob
import os
import re

import cv2
import numpy as np
import pandas as pd

NOZZLE_BOX = (410, 440, 300, 360)   # row start, row end, col start, col end
MELT_BOX = (340, 400, 310, 350)
CONE_BOX = (260, 400, 250, 420)
JET_BAND = (200, 260, 130, 530)
UPPER_BAND = (120, 180, 60, 600)
UPPER_THRESHOLD = 5
KERNEL = np.ones((1, 25), np.uint8)
DIP_THRESHOLD = 8

def nozzle_in_view(img):
    r0, r1, c0, c1 = NOZZLE_BOX
    box = img[r0:r1, c0:c1]
    return bool((box < 100).mean() > 0.5)

def melt_fraction(img):
    r0, r1, c0, c1 = MELT_BOX
    box = img[r0:r1, c0:c1]
    return round(float((box < 100).mean()), 2)

def narrow_fraction(img, box, threshold):
    r0, r1, c0, c1 = box
    narrow = cv2.morphologyEx(img[r0:r1, c0:c1], cv2.MORPH_BLACKHAT, KERNEL)
    return float((narrow.max(axis=1) > threshold).mean())

def strand_low(img):
    return bool(narrow_fraction(img, JET_BAND, DIP_THRESHOLD) > 0.5)

def jet_present(img):
    upper = narrow_fraction(img, UPPER_BAND, UPPER_THRESHOLD) > 0.5
    return bool(strand_low(img) and upper)

def cone_shape(img):
    r0, r1, c0, c1 = CONE_BOX
    mask = img[r0:r1, c0:c1] < 100
    width = mask.sum(axis=1)
    body = width > 6
    height = int(body.sum())
    area = int(width[body].sum())
    base = int(width[-5:].max())
    if height < 10 or base == 0:
        return area, height, base, 0.0, "none"
    fullness = area / (base * height)
    state = "blob" if fullness > 0.8 else "cone"
    return area, height, base, round(fullness, 2), state

rows = []
for folder in sorted(glob.glob("data/frames/*")):
    video = os.path.basename(folder)
    if "DIFFLIGHT" in video:
        continue
    voltage = float(re.search(r"([\d.]+)kV", video).group(1))
    paths = sorted(glob.glob(folder + "/*.jpg"))
    for i, path in enumerate(paths):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        area, height, base, fullness, state = cone_shape(img)
        rows.append({
            "video": video,
            "voltage_kV": voltage,
            "frame": i + 1,
            "t_s": i / 10,
            "path": path,
            "nozzle_in_view": nozzle_in_view(img),
            "jet_present": jet_present(img),
            "strand_low": strand_low(img),
            "melt_fraction": melt_fraction(img),
            "cone_area": area,
            "cone_height": height,
            "cone_base_width": base,
            "fullness": fullness,
            "cone_state": state,
        })
    print(video, len(paths), "frames done")

df = pd.DataFrame(rows)
df.to_csv("results/frame_measurements.csv", index=False)

print(df.shape)
print(df.groupby("voltage_kV")[["nozzle_in_view", "jet_present"]].mean().round(3))
print(pd.crosstab(df["voltage_kV"], df["cone_state"]))
