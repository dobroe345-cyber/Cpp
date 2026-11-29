#!/usr/bin/env python3
"""Turns the white-background JPEG icons of icons/resources into transparent PNGs of the same name (180x180).

    python3 tools/icons2png.py [icons/resources]

The white background is found by a flood fill from the picture border (so white highlights INSIDE an item stay opaque);
the soft grey floor shadow under the item becomes a translucent black shadow, so the icon sits on any slot colour.
Needs Pillow and numpy.
"""
import os, sys
from collections import deque

import numpy as np
from PIL import Image

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'icons', 'resources')
OUT = 180
BG = 168          # a border-connected, nearly grey pixel whose darkest channel is above this belongs to the background / floor shadow
SAT = 26          # ... and whose channels differ by less than this (the items themselves are coloured or dark)


def convert(path):
    im = Image.open(path).convert('RGB')
    if im.size != (OUT, OUT):
        im = im.resize((OUT, OUT), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32)
    h, w, _ = a.shape
    m = a.min(axis=2)
    cand = (m >= BG) & ((a.max(axis=2) - m) < SAT)
    bg = np.zeros((h, w), bool)
    q = deque()
    for x in range(w):
        for y in (0, h - 1):
            if cand[y, x] and not bg[y, x]:
                bg[y, x] = True; q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if cand[y, x] and not bg[y, x]:
                bg[y, x] = True; q.append((y, x))
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and cand[ny, nx] and not bg[ny, nx]:
                bg[ny, nx] = True; q.append((ny, nx))
    # background / shadow: black with an alpha that grows with the darkness (white = fully transparent)
    shadow = np.clip((250.0 - m) / 80.0 * .5, 0, .5)
    alpha = np.where(bg, shadow, 1.0)
    rgb = np.where(bg[..., None], 0.0, a)
    # object pixels that touch the background: 1 px feather so the cut-out has no hard white fringe
    from_bg = np.zeros((h, w), bool)
    from_bg[1:, :] |= bg[:-1, :]; from_bg[:-1, :] |= bg[1:, :]; from_bg[:, 1:] |= bg[:, :-1]; from_bg[:, :-1] |= bg[:, 1:]
    edge = from_bg & ~bg
    lum = a.mean(axis=2)
    alpha = np.where(edge, np.clip(1.0 - (lum - 150.0) / 105.0, .35, 1.0), alpha)
    out = np.dstack([rgb, alpha * 255.0]).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, 'RGBA')


for f in sorted(os.listdir(SRC)):
    if f.lower().endswith(('.jpg', '.jpeg')):
        dst = os.path.join(SRC, os.path.splitext(f)[0] + '.png')
        convert(os.path.join(SRC, f)).save(dst, optimize=True)
        print(dst, os.path.getsize(dst))
