#!/bin/bash
# Extracts frames from every video at 10 fps, scaled to 648x486

for f in data/videos/*.mp4; do
    name=$(basename "$f" .mp4)
    mkdir -p "data/frames/$name"
    ffmpeg -i "$f" -vf "fps=10,scale=648:486" -q:v 3 "data/frames/$name/f_%06d.jpg"
done
