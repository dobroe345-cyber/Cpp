#!/usr/bin/env python3
# The textures of the weapons for the game: colour with the occlusion in it (512, webp) and the shine of the metal (256, grey) -> models/Weapons/game/<item>.webp, <item>_m.webp
# python3 tools/pack_weapons_tex.py      (needs pillow and numpy)
import glob, json, os
import numpy as np
from PIL import Image
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); out = os.path.join(root, 'models/Weapons/game'); os.makedirs(out, exist_ok=True)
for f in sorted(glob.glob(os.path.join(root, 'Animations/Weapons/*/*.json'))):
    if 'player' in f: continue
    j = json.load(open(f)); d = os.path.dirname(os.path.join(root, j['model_low'])) + '/textures/'; n = j['item']
    c = np.asarray(Image.open(d + n + '_low_c.jpg').convert('RGB'), float); o = np.asarray(Image.open(d + n + '_low_orm.jpg').convert('RGB'), float)/255   # the light model has its own layout
    c *= (.35 + .65*o[..., :1])
    c = 275*(np.clip(c, 0, 255)/255)**.8   # the light of the game is simpler than the one the colours were made for: a little lighter
    Image.fromarray(np.clip(c, 0, 255).astype('uint8')).save(f'{out}/{n}.webp', quality=86, method=6)
    m = np.clip(o[..., 2]*(1 - o[..., 1]*.75) + (1 - o[..., 2])*.12*(1 - o[..., 1]), 0, 1)**.7
    g = Image.fromarray((m*255).astype('uint8')).resize((256, 256), Image.LANCZOS).convert('RGB')
    if os.path.exists(d + n + '_low_e.jpg'): g = Image.merge('RGB', (Image.open(d + n + '_low_e.jpg').convert('L').resize((256, 256), Image.LANCZOS),) + g.split()[1:])   # red: what glows (the embers of the torch)
    g.save(f'{out}/{n}_m.webp', quality=80, method=6)
    print(n, os.path.getsize(f'{out}/{n}.webp'), os.path.getsize(f'{out}/{n}_m.webp'), 'rough %.2f metal %.2f' % (o[..., 1].mean(), o[..., 2].mean()))
# the fire of the torch: 32 pictures, 8 x 4, on black (the game takes the brightest colour for the alpha)
f = np.asarray(Image.open(os.path.join(root, 'models/Weapons/Tools/textures/torch_flame.png')).convert('RGBA'), float)/255; f = Image.fromarray((f[..., :3]*f[..., 3:]*255).round().astype('uint8')).resize((512, 512), Image.LANCZOS)
f.save(f'{out}/torch_flame.webp', quality=80, method=6); print('torch_flame', os.path.getsize(f'{out}/torch_flame.webp'))
