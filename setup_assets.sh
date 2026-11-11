#!/bin/sh
# Create asset directories and download the model and demo image.
set -eu

# Resolve paths relative to this script, regardless of the caller's directory.
cd "$(dirname "$0")"

mkdir -p models data

(cd models && sh download_model.sh)
(cd data && sh download_icdar2015.sh)