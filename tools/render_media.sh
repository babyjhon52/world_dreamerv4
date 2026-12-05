#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
work=runs/manim
output=runs/rendered
mkdir -p "$output"
python -m manim --silent -r 1280,720 --fps 15 --format png -s --media_dir "$work" \
    tools/study_manim.py StudyOverview
python -m manim --silent -r 960,540 --fps 15 --disable_caching --media_dir "$work" \
    tools/study_manim.py TypicalGeneration ErrorGeneration
cp "$work/images/study_manim/StudyOverview_ManimCE_v0.19.1.png" "$output/overview.png"
for item in TypicalGeneration ErrorGeneration; do
    case "$item" in
        TypicalGeneration) name=typical ;;
        ErrorGeneration) name=error ;;
    esac
    cp "$work/videos/study_manim/540p15/$item.mp4" "$output/$name.mp4"
    ffmpeg -y -loglevel error -i "$output/$name.mp4" \
        -filter_complex 'fps=10,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse' \
        "$output/$name.gif"
done
