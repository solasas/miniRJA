"""South of Dowleswaram Barrage: Konaseema around Bobbarlanka and Atreyapuram.

Reads r8.json (water, canals, roads) and r9.json (villages, landmarks) from Overpass
(queries in tools/q8.txt, tools/q9.txt) and writes map-south.js with `const SOUTH = {...}`.
Same projection as gen_map_data.py: (17.0 N, 81.77 E), 1 unit = 15 m, x east, z south.
"""
import json, math, base64, io
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

LAT0, LON0, M = 17.0, 81.77, 15.0
KX = 111320 * math.cos(math.radians(LAT0)) / M
KZ = 110574 / M
def P(lat, lon): return (round((lon - LON0) * KX, 2), round(-(lat - LAT0) * KZ, 2))

r8 = json.load(open('r8.json'))['elements']
r9 = json.load(open('r9.json'))['elements']

# the region starts just above the barrage; the town model stops drawing water there
X0, X1, Z0, Z1 = -480.0, 580.0, 440.0, 1420.0
NORTH_ROADS_END = 476.0
RES = 2.0
W, H = int((X1 - X0) / RES), int((Z1 - Z0) / RES)
xs = X0 + (np.arange(W) + 0.5) * RES

def fill_parity(segs, out):
    """Even-odd scanline fill of a set of closed outlines."""
    if not segs: return
    S = np.array([[a[0], a[1], b[0], b[1]] for a, b in segs])
    for j in range(H):
        z = Z0 + (j + 0.5) * RES
        za, zb = S[:, 1], S[:, 3]
        hit = ((za <= z) & (zb > z)) | ((zb <= z) & (za > z))
        if not hit.any(): continue
        s = S[hit]
        t = (z - s[:, 1]) / (s[:, 3] - s[:, 1])
        cx = np.sort(s[:, 0] + t * (s[:, 2] - s[:, 0]))
        out[j] |= (np.searchsorted(cx, xs) % 2 == 1)

water = np.zeros((H, W), dtype=bool)
for e in r8:
    t = e.get('tags', {})
    if e['type'] == 'relation' and t.get('natural') == 'water':
        segs = []
        for m in e['members']:
            g = m.get('geometry') or []
            segs += [(P(a['lat'], a['lon']), P(b['lat'], b['lon'])) for a, b in zip(g, g[1:]) if a and b]
        fill_parity(segs, water)
    elif e['type'] == 'way' and (t.get('natural') == 'water' or t.get('waterway') == 'riverbank'):
        g = e['geometry']
        if len(g) < 4 or (g[0]['lat'], g[0]['lon']) != (g[-1]['lat'], g[-1]['lon']): continue
        fill_parity([(P(a['lat'], a['lon']), P(b['lat'], b['lon'])) for a, b in zip(g, g[1:])], water)

# canals are lines in OSM: draw them a couple of pixels wide
img = Image.fromarray((water * 255).astype(np.uint8))
dr = ImageDraw.Draw(img)
canals = []
for e in r8:
    t = e.get('tags', {})
    if e['type'] == 'way' and t.get('waterway') == 'canal':
        pts = [P(p['lat'], p['lon']) for p in e['geometry']]
        dr.line([((x - X0) / RES, (z - Z0) / RES) for x, z in pts], fill=255, width=2)
        canals.append({'name': t.get('name', ''), 'p': [list(p) for p in pts[::2] + [pts[-1]]]})
img = img.filter(ImageFilter.MedianFilter(3))
water = np.array(img) > 127
sand = np.array(img.filter(ImageFilter.MaxFilter(3))) > 127
R = np.array(Image.fromarray((water * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.5)))
G = np.array(Image.fromarray((sand * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0)))
B = np.array(Image.fromarray((water * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(6)))
rgb = np.stack([R, G, B], -1).astype(np.uint8)
buf = io.BytesIO(); Image.fromarray(rgb, 'RGB').save(buf, 'PNG', optimize=True)

# ---------------- roads ----------------
CLS = {'trunk': 0, 'primary': 0, 'secondary': 1, 'tertiary': 2}
nodepos, ways = {}, []
for e in r8:
    t = e.get('tags', {})
    if e['type'] != 'way' or t.get('highway') not in CLS: continue
    for nid, p in zip(e['nodes'], e['geometry']): nodepos[nid] = P(p['lat'], p['lon'])
    ways.append((t, e['nodes']))
use = defaultdict(int)
for _, ids in ways:
    for k, n in enumerate(ids): use[n] += 2 if k in (0, len(ids) - 1) else 1
def simplify(pts, tol):
    if len(pts) < 3: return pts
    a, b = np.array(pts[0]), np.array(pts[-1]); ab = b - a; L = np.linalg.norm(ab) or 1e-9
    d = [abs(np.cross(ab, np.array(p) - a)) / L for p in pts[1:-1]]
    i = int(np.argmax(d)) + 1
    if d[i - 1] > tol: return simplify(pts[:i + 1], tol)[:-1] + simplify(pts[i:], tol)
    return [pts[0], pts[-1]]
node_index = {}
def ni(n):
    if n not in node_index: node_index[n] = len(node_index)
    return node_index[n]
roads = []
for t, ids in ways:
    start = 0
    for k in range(1, len(ids)):
        if k < len(ids) - 1 and use[ids[k]] < 2: continue
        ns = ids[start:k + 1]; start = k
        # the town model already has the roads north of the barrage
        if min(nodepos[n][1] for n in ns) < NORTH_ROADS_END: continue
        if not all(X0 <= nodepos[n][0] <= X1 and nodepos[n][1] <= Z1 for n in ns): continue
        pts = simplify([nodepos[n] for n in ns], 0.4)
        if sum(math.dist(p, q) for p, q in zip(pts, pts[1:])) < 0.5: continue
        roads.append({'a': ni(ns[0]), 'b': ni(ns[-1]), 'c': CLS[t['highway']], 'p': [list(p) for p in pts], 'h': [0] * len(pts), 'br': 0})

# ---------------- places ----------------
villages, poi = [], {}
for e in r9:
    t = e.get('tags', {}); c = e.get('center', e)
    x, z = P(c['lat'], c['lon'])
    if not (X0 <= x <= X1 and Z0 <= z <= Z1): continue
    if t.get('place') in ('village', 'hamlet', 'town') and t.get('name'):
        villages.append({'name': t['name'], 'x': x, 'z': z, 'big': t['name'] in ('Atreyapuram', 'Kadiyam', 'Bobbarlanka', 'Vadapalle')})
    n = t.get('name', '')
    if 'Vadapalli Venkateswara' in n: poi['vadapalli'] = (x, z)
    if n == 'Sree Lakshmi Venkateswara Swamy Temple': poi['atreyapuramTemple'] = (x, z)
    if 'ATREYAPURAM' in n.upper() and 'BUS' in n.upper(): poi['atreyapuramBus'] = (x, z)
    if n == 'Bobbarlanka Bus Stop': poi['bobbarlankaBus'] = (x, z)

def is_water(x, z):
    i, j = int((x - X0) / RES), int((z - Z0) / RES)
    return 0 <= i < W and 0 <= j < H and bool(water[j, i])

data = {
    'mask': {'png': base64.b64encode(buf.getvalue()).decode(), 'x0': X0, 'x1': X1, 'z0': Z0, 'z1': Z1, 'w': W, 'h': H},
    'nodes': len(node_index), 'roads': roads, 'canals': canals, 'villages': villages, 'poi': poi,
}
s = json.dumps(data, separators=(',', ':'))
open('south.js', 'w').write('// Konaseema south of Dowleswaram Barrage, from OpenStreetMap (ODbL). Generated by tools/gen_south.py\nconst SOUTH = ' + s + ';\n')
print('bytes', len(s), 'roads', len(roads), 'nodes', len(node_index), 'villages', len(villages), 'canals', len(canals), 'mask', W, H)
print('poi', poi)
print('water fraction', round(water.mean(), 3))
for v in villages:
    if v['big']: print(v, 'WATER' if is_water(v['x'], v['z']) else '')
Image.fromarray(rgb, 'RGB').save('south_preview.png')
