#!/bin/bash
# Makes the models, textures and icons of the door, the double door, the wardrobe, the furnace and the sleeping bag anew (about 40 s) and puts them in their places.
# Needs g++ and ImageMagick (convert). The models are described in tools/make_items_models.h.
set -e
cd "$(dirname "$0")/.."
T=$(mktemp -d)
g++ -O3 -std=c++17 -pthread tools/make_items.cpp -o "$T/make_items"
"$T/make_items" "$T"
cp "$T"/*.glb models/Building/Subjects/
for f in "$T"/item_*.ppm; do convert "$f" -sampling-factor 4:2:0 -quality 86 "models/Building/textures/$(basename "$f" .ppm).jpg"; done
for f in "$T"/icon_*.pam; do n=$(basename "$f" .pam); convert "$f" -define png:compression-level=9 "icons/items/${n#icon_}.png"; done
rm -r "$T"
