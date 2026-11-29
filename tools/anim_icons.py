#!/usr/bin/env python3
"""Draws the emote icons: icons/anim/{wave,macarena,silly,sit}.png (red line art like icons/build) and icons/items/anim.png (the menu button). Needs Pillow."""
import os
from PIL import Image, ImageDraw
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
SS = 4

def fig(path, size, limbs, head, col, w, fill=None, extra=None):
    S = size*SS; im = Image.new('RGBA', (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im); k = S/256.
    def line(pts, width, c):
        P = [(x*k, y*k) for x, y in pts]
        for a, b in zip(P, P[1:]): d.line([a, b], fill=c, width=int(width*k))
        for x, y in P: d.ellipse([x - width*k/2, y - width*k/2, x + width*k/2, y + width*k/2], fill=c)
    for pts in limbs: line(pts, w, col)
    hx, hy, hr = head
    d.ellipse([(hx - hr - w/2)*k, (hy - hr - w/2)*k, (hx + hr + w/2)*k, (hy + hr + w/2)*k], fill=col)
    if fill: d.ellipse([(hx - hr + w/2)*k, (hy - hr + w/2)*k, (hx + hr - w/2)*k, (hy + hr - w/2)*k], fill=fill)
    if extra: extra(d, k)
    im = im.resize((size, size), Image.LANCZOS); im.save(path); print('wrote', path)

RED = (235, 45, 35, 255); W = 15
body = [[(128, 80), (128, 152)]]
legs_n = [[(128, 152), (110, 200), (108, 244)], [(128, 152), (148, 200), (150, 244)]]
os.makedirs(os.path.join(ROOT, 'icons/anim'), exist_ok=True)
def arcs(d, k):
    for r in (20, 34, 48):
        d.arc([(184 - r)*k, (30 - r)*k, (184 + r)*k, (30 + r)*k], 300, 350, fill=RED, width=int(9*k))
fig(os.path.join(ROOT, 'icons/anim/wave.png'), 256, body + legs_n + [[(128, 94), (174, 70), (184, 24)], [(128, 94), (98, 130), (94, 168)]], (128, 52, 22), RED, W, (255, 252, 252, 255), arcs)
fig(os.path.join(ROOT, 'icons/anim/macarena.png'), 256, body + [[(128, 152), (100, 200), (96, 244)], [(128, 152), (156, 200), (162, 244)], [(128, 94), (176, 94), (226, 94)], [(128, 94), (92, 120), (150, 126)]], (128, 52, 22), RED, W, (255, 252, 252, 255))
def notes(d, k):
    for cx, cy in ((34, 70), (222, 120)):
        d.ellipse([(cx - 11)*k, (cy - 8)*k, (cx + 11)*k, (cy + 8)*k], fill=RED); d.line([((cx + 10)*k, (cy - 2)*k), ((cx + 10)*k, (cy - 46)*k)], fill=RED, width=int(7*k))
fig(os.path.join(ROOT, 'icons/anim/silly.png'), 256, [[(128, 80), (126, 152)]] + [[(126, 152), (104, 202), (104, 244)], [(126, 152), (176, 178), (152, 222)], [(128, 94), (84, 66), (58, 22)], [(128, 94), (172, 62), (200, 30)]], (128, 52, 22), RED, W, (255, 252, 252, 255), notes)
fig(os.path.join(ROOT, 'icons/anim/sit.png'), 256, [[(104, 88), (104, 168)], [(104, 168), (186, 168), (190, 238)], [(104, 108), (146, 140), (174, 154)], [(70, 188), (206, 188)], [(80, 188), (80, 244)], [(196, 188), (196, 244)]], (106, 58, 22), RED, W, (255, 252, 252, 255))

# the button: a little blue dancer with a gold note, in the colours of the plan icon
def btn():
    size = 180; S = size*SS; k = S/180.; im = Image.new('RGBA', (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    def line(pts, width, c):
        P = [(x*k, y*k) for x, y in pts]
        for a, b in zip(P, P[1:]): d.line([a, b], fill=c, width=int(width*k))
        for x, y in P: d.ellipse([x - width*k/2, y - width*k/2, x + width*k/2, y + width*k/2], fill=c)
    dark = (30, 62, 112, 255); mid = (62, 112, 180, 255); lt = (150, 196, 245, 255)
    limbs = [[(88, 62), (86, 104)], [(86, 104), (68, 142), (62, 168)], [(86, 104), (110, 128), (104, 158)], [(88, 70), (52, 54), (38, 24)], [(88, 70), (120, 50), (136, 20)]]
    for c, w in ((dark, 19), (mid, 13), (lt, 6)):
        for pts in limbs: line(pts, w, c)
        r = {19: 20, 13: 17, 6: 11}[w]; hx, hy = 88, 38
        d.ellipse([(hx - r)*k, (hy - r)*k, (hx + r)*k, (hy + r)*k], fill=c)
    gold = (255, 205, 60, 255); gd = (170, 110, 10, 255)
    for cx, cy in ((142, 118), (36, 96)):
        for c, e in ((gd, 3), (gold, 0)):
            d.ellipse([(cx - 11 - e)*k, (cy - 8 - e)*k, (cx + 11 + e)*k, (cy + 8 + e)*k], fill=c); d.line([((cx + 9)*k, (cy - 2)*k), ((cx + 9)*k, (cy - 40)*k)], fill=c, width=int((6 + 2*e)*k))
    im.resize((size, size), Image.LANCZOS).save(os.path.join(ROOT, 'icons/items/anim.png')); print('wrote icons/items/anim.png')
btn()
