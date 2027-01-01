#!/usr/bin/env python3
# python3 tools/stamp.py <folder with index.html>   (build.sh runs it on GitHub)
# Writes the sums of the files the game loads (models, sounds) into the page: var FH={...}. With them a phone keeps the files that did not change and downloads only the new ones after an update (see fileGet in index.html).
import hashlib, json, os, re, sys
root = sys.argv[1] if len(sys.argv) > 1 else '.'
fh = {}
for top in ('models', 'sounds'):
    for d, _, fs in os.walk(os.path.join(root, top)):
        rel = os.path.relpath(d, root).replace(os.sep, '/')
        if rel.startswith(('models/Monuments/Basic', 'models/Boxes/Basic', 'models/tree_assets', 'models/assets_Creatures')) or 'tri_trimmed' in rel or (rel.startswith('models/Weapons') and not rel.startswith('models/Weapons/game')): continue   # originals: the game never loads them
        for f in fs:
            if not re.search(r'\.(glb|bin|mon|jpg|webp|mp3|m4a)$', f) or f.endswith('_n.jpg') or (rel.endswith('/textures') and f.endswith('_c.jpg')): continue
            with open(os.path.join(d, f), 'rb') as h: fh[rel + '/' + f] = hashlib.sha1(h.read()).hexdigest()[:10]
p = os.path.join(root, 'index.html'); s = open(p, encoding='utf-8').read(); n = len(re.findall(r'^var FH=\{.*\};$', s, re.M))
assert n == 1, 'var FH not found in index.html'
s = re.sub(r'^var FH=\{.*\};$', lambda m: 'var FH=' + json.dumps(dict(sorted(fh.items())), separators=(',', ':')) + ';', s, flags=re.M)
open(p, 'w', encoding='utf-8').write(s); print(len(fh), 'files stamped')
