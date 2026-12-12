import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = "data/frames/Pulsing_3.7kV_23G_3.5mm_0.5bar_340CTS/f_001000.jpg"
img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
print(img.shape, img.dtype, img.min(), img.max())

fig, ax = plt.subplots(figsize=(10, 7.5))
ax.imshow(img, cmap="gray")
ax.set_xticks(range(0, 648, 50))
ax.set_yticks(range(0, 486, 50))
ax.grid(color="red", linewidth=0.5)
fig.savefig("results/frame_check.png", dpi=150)
