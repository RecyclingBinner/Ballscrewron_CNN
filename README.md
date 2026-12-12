# Ballscrewron_CNN

Term project for BioE Computational Tools (Fall 2026): detecting jet breakage
in melt electrowriting (MEW) video with a convolutional neural network.

## Overview

This project takes MEW videos, pulls them into a frames folder as individual frames, measures and labels said frames, and saves the labels to a CSV. The labeled frames are then used to
train a CNN to detect whether an MEW jet is present in each frame, which shows when the jet has broken during printing. The measurement settings are tuned to the backlit camera view in
these videos and would need adjusting for other footage.

## Data

| Data | Source | Location in repo |
|------|--------|------------------|
| Ten MEW printing videos (`.mp4`, 20 GB) | Dalton Lab, recorded August 2022 | `data/videos/` (not tracked) |
| Extracted frames (`.jpg`) | Made by `scripts/extract_frames.sh` | `data/frames/` (not tracked) |

Raw data are not stored in this repository (`data/` is in `.gitignore`).
To reproduce, create `data/videos/` and place the ten videos in it.

## Repository structure

```
Ballscrewron_CNN/
├── README.md                    <- you are here
├── environment.yml              <- conda environment
├── data/                        <- videos and frames (not tracked)
├── scripts/
│   ├── extract_frames.sh        <- video to frames with ffmpeg
│   ├── check_frame.py           <- view one frame with a pixel grid
│   ├── measure_frames.py        <- nozzle, jet and cone measurements per frame
│   ├── events_and_labels.py     <- break and restart events, frame labels
│   ├── train_cnn.py             <- ResNet-18 training, with --holdout option
│   ├── train_cnn.sbatch         <- SLURM job script for Talapas
│   └── evaluate.py              <- metrics and figures
├── results/                     <- tables (.csv) and figures (.png)
│   └── talapas/                 <- predictions and log from the Talapas run
├── Term_Project_Report.qmd      <- Quarto report source
└── term_project_report.html     <- rendered report
```

## Requirements

- conda, with the environment in `environment.yml` (Python, pandas, matplotlib,
  OpenCV, scikit-learn, PyTorch, torchvision; ffmpeg is installed with OpenCV)
- Quarto >= 1.4
- A GPU for training (the reported run used one GPU on the Talapas `gpu` partition)

```bash
conda env create -f environment.yml
conda activate MEW_CNN
```

## Reproducing the analysis

From the project root:

```bash
# 1. extract frames at 10 fps, 648x486
bash scripts/extract_frames.sh

# 2. measure every frame; writes results/frame_measurements.csv
python scripts/measure_frames.py

# 3. find break events and label frames; writes results/events.csv, results/labels.csv
python scripts/events_and_labels.py

# 4. train nine models, each tested on one video it never saw (on Talapas)
sbatch scripts/train_cnn.sbatch

# 5. metrics and figures
python scripts/evaluate.py

# 6. render the report
quarto render Term_Project_Report.qmd
```

Step 4 on Talapas needs the repository cloned there, the environment built,
and `data/frames/` uploaded. Prediction files from that run go in `results/talapas/`.

Expected runtime: about 8 minutes for frame extraction and 5 for measurement
on a laptop; 21 minutes for training on one Talapas GPU node.

## Contact

Andre Olarra

andco@uoregon.edu
