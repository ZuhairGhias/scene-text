#!/bin/sh
# Download ICDAR2015 test data from a pinned mirror.
# Checksums match MMOCR v1.0.1. Run from the data directory.
set -eu

if [ "$(basename "$PWD")" != "data" ]; then
    echo "Run this script from a directory named data." >&2
    exit 1
fi

base="https://huggingface.co/datasets/dlxjj/ICDAR2015/resolve/58ed0792a6cd437674036f21ad0488354eda4387"

for archive in ch4_test_images.zip Challenge4_Test_Task1_GT.zip; do
    if [ ! -f "$archive" ]; then
        curl --fail --location "$base/$archive" --output "$archive"
    fi
done

md5sum --check <<'CHECKSUMS'
97e4c1ddcf074ffcc75feff2b63c35dd  ch4_test_images.zip
8bce173b06d164b98c357b0eb96ef430  Challenge4_Test_Task1_GT.zip
CHECKSUMS

mkdir -p icdar2015/images icdar2015/gt
unzip -n ch4_test_images.zip -d icdar2015/images
unzip -n Challenge4_Test_Task1_GT.zip -d icdar2015/gt