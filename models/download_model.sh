#!/bin/sh
set -eu

if [ "$(basename "$PWD")" != "models" ]; then
    echo "Run this script from a directory named models." >&2
    exit 1
fi

model=dbnet_resnet18_fpnc_1200e_icdar2015_20220825_221614-7c0e94f2.pth
url="https://download.openmmlab.com/mmocr/textdet/dbnet/dbnet_resnet18_fpnc_1200e_icdar2015/$model"

if [ ! -f "$model" ]; then
    curl --fail --location "$url" --output "$model"
fi

printf '%s  %s\n' \
    '7c0e94f2f52e014fa423f489e059640e10f765f3c34f38b80454d7b850174cfb' \
    "$model" | sha256sum --check