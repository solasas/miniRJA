"""Upriver to Papikondalu: the Godavari from Rajahmundry to Perantalapalli.

Reads r10.json (places, peaks, boat points) and r11.json (water, roads, dams) from Overpass
(queries tools/q10.txt, tools/q11.txt) and writes map-papi.js with `const PAPI = {...}`:
  - a coarse water mask (6 units = 90 m per pixel)
  - main roads, and the road leg from Rajahmundry to the boarding point (shortest path on OSM roads)
  - the tour boat channel from the boarding point to Perantalapalli, kept to mid-river
  - named peaks of the Papikondalu hills, villages, and the Polavaram dam works
Same projection as gen_map_data.py: (17.0 N, 81.77 E), 1 unit = 15 m, x east, z south.
"""
import json, math, base64, io, heapq
from collections import defaultdict, deque
import numpy as np
from PIL import Image, ImageFilter

LAT0, LON0, M = 17.0, 81.77, 15.0
KX = 111320 * math.cos(math.radians(LAT0)) / M
KZ = 110574 / M
def P(lat, lon): return (round((lon - LON0) * KX, 1), round(-(lat - LAT0) * KZ, 1))

r10 = json.load(open('r10.json'))['elements']
r11 = json.load(open('r11.json'))['elements']

# the town model's map stops at z = -330; this region continues north from there
X0, X1, Z0, Z1 = -3000.0, 480.0, -3800.0, -330.0
RES = 6.0
W, H = int((X1 - X0) / RES), int((Z1 - Z0) / RES)
xs = X0 + (np.arange(W) + 0.5) * RES

def fill_parity(segs, out):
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
for e in r11:
    t = e.get('tags', {})
    if t.get('natural') != 'water' and t.get('waterway') != 'riverbank': continue
    if e['type'] == 'relation':
        segs = []
        for m in e['members']:
            g = m.get('geometry') or []
            segs += [(P(a['lat'], a['lon']), P(b['lat'], b['lon'])) for a, b in zip(g, g[1:]) if a and b]
        fill_parity(segs, water)
    else:
        g = e['geometry']
        if len(g) > 3: fill_parity([(P(a['lat'], a['lon']), P(b['lat'], b['lon'])) for a, b in zip(g, g[1:])], water)
img = Image.fromarray((water * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(3))
water = np.array(img) > 127
sand = np.array(img.filter(ImageFilter.MaxFilter(3))) > 127
R = np.array(Image.fromarray((water * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6)))
G = np.array(Image.fromarray((sand * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8)))
B = np.array(Image.fromarray((water * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4)))
rgb = np.stack([R, G, B], -1).astype(np.uint8)
buf = io.BytesIO(); Image.fromarray(rgb).save(buf, 'PNG', optimize=True)

def px(x, z): return int((x - X0) / RES), int((z - Z0) / RES)
def wx(i, j): return (round(X0 + (i + 0.5) * RES, 1), round(Z0 + (j + 0.5) * RES, 1))

# distance from the bank, in pixels, for every water pixel (BFS from land)
dist = np.full((H, W), -1, dtype=np.int32)
q = deque()
for j, i in zip(*np.where(~water)): dist[j, i] = 0; q.append((j, i))
while q:
    j, i = q.popleft()
    for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a, b = j + dj, i + di
        if 0 <= a < H and 0 <= b < W and dist[a, b] < 0: dist[a, b] = dist[j, i] + 1; q.append((a, b))

def nearest_water(x, z, min_depth=1):
    i0, j0 = px(x, z); best = None
    for r in range(0, 60):
        for j in range(j0 - r, j0 + r + 1):
            for i in range(i0 - r, i0 + r + 1):
                if 0 <= j < H and 0 <= i < W and water[j, i] and dist[j, i] >= min_depth:
                    d = (i - i0) ** 2 + (j - j0) ** 2
                    if best is None or d < best[0]: best = (d, i, j)
        if best: return best[1], best[2]
    raise SystemExit(f'no water near {x},{z}')

def channel(a, b):
    """Shortest water path, steering away from the banks."""
    (si, sj), (ti, tj) = a, b
    cost = {(sj, si): 0.0}; prev = {}; pq = [(0.0, sj, si)]
    while pq:
        c, j, i = heapq.heappop(pq)
        if (j, i) == (tj, ti): break
        if c > cost[(j, i)]: continue
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                if not (dj or di): continue
                y, x = j + dj, i + di
                if not (0 <= y < H and 0 <= x < W and water[y, x]): continue
                step = math.hypot(dj, di) * (1 + 6.0 / (dist[y, x] + 0.5))
                nc = c + step
                if nc < cost.get((y, x), 1e18): cost[(y, x)] = nc; prev[(y, x)] = (j, i); heapq.heappush(pq, (nc, y, x))
    path = [(tj, ti)]
    while path[-1] != (sj, si): path.append(prev[path[-1]])
    pts = [wx(i, j) for j, i in path[::-1]]
    # smooth, then thin to roughly every 18 units
    sm = [pts[0]]
    for k in range(1, len(pts) - 1):
        a, b, c = pts[max(0, k - 3)], pts[k], pts[min(len(pts) - 1, k + 3)]
        sm.append((round((a[0] + b[0] + c[0]) / 3, 1), round((a[1] + b[1] + c[1]) / 3, 1)))
    sm.append(pts[-1])
    out = [sm[0]]
    for p in sm[1:]:
        if math.dist(p, out[-1]) >= 18: out.append(p)
    if out[-1] != sm[-1]: out.append(sm[-1])
    return [list(p) for p in out]

# ---------------- places ----------------
places, peaks, poi = [], [], {}
for e in r10:
    t = e.get('tags', {}); c = e.get('center', e)
    x, z = P(c['lat'], c['lon'])
    if not (X0 <= x <= X1 and Z0 <= z <= Z1): continue
    n = t.get('name', '')
    if t.get('natural') == 'peak':
        ele = t.get('ele')
        peaks.append({'name': n, 'x': x, 'z': z, 'ele': float(ele) if ele and ele.replace('.', '').isdigit() else None})
    elif t.get('place') in ('village', 'hamlet', 'town') and e['type'] == 'node':
        places.append({'name': n, 'x': x, 'z': z})
    if n == 'Perantalapalle Boating point': poi['perantalapalli'] = (x, z)
    if n == 'Perantalapalli Shivalayam Temple': poi['perantalapalliTemple'] = (x, z)
    if n == 'Polavaram Boat point': poi['polavaramBoat'] = (x, z)
    if n == 'Polavaram dam view point': poi['damView'] = (x, z)
    if n == 'Gonduru': poi['gonduru'] = (x, z)
    if n == 'Pochavaram Boating Point': poi['pochavaram'] = (x, z)

dams = []
for e in r11:
    t = e.get('tags', {})
    if t.get('waterway') == 'dam' or t.get('man_made') == 'dam':
        dams.append({'name': t.get('name', 'Dam'), 'p': [list(P(g['lat'], g['lon'])) for g in e['geometry']]})

# ---------------- boat channel ----------------
# Gandi Pochamma (the boarding point) isn't in OSM; NativePlanet places it at Gonduru village,
# so the route starts on the water nearest Gonduru.
board = nearest_water(*poi['gonduru'], min_depth=1)
end = nearest_water(*poi['perantalapalli'], min_depth=1)
boat = channel(board, end)
poi['boarding'] = tuple(boat[0])

# ---------------- roads ----------------
CLS = {'trunk': 0, 'primary': 0, 'secondary': 1, 'tertiary': 2, 'unclassified': 2}
nodepos, ways = {}, []
for e in r11:
    t = e.get('tags', {})
    if e['type'] != 'way' or t.get('highway') not in CLS: continue
    for nid, g in zip(e['nodes'], e['geometry']): nodepos[nid] = P(g['lat'], g['lon'])
    ways.append((CLS[t['highway']], e['nodes']))
adj = defaultdict(list)
for c, ns in ways:
    for a, b in zip(ns, ns[1:]):
        L = math.dist(nodepos[a], nodepos[b]) * (1.0 if c < 2 else 1.25)   # prefer bigger roads a little
        adj[a].append((b, L)); adj[b].append((a, L))
def nearest_node(x, z): return min(adj, key=lambda n: math.dist(nodepos[n], (x, z)))
# Rajahmundry's north edge (where this region meets the town model) to the boarding point
def component(n0):
    seen, stack = {n0}, [n0]
    while stack:
        n = stack.pop()
        for m, _ in adj[n]:
            if m not in seen: seen.add(m); stack.append(m)
    return seen
def dijkstra(a, b):
    best, prev, pq = {a: 0.0}, {}, [(0.0, a)]
    while pq:
        d, n = heapq.heappop(pq)
        if n == b: break
        if d > best[n]: continue
        for m, L in adj[n]:
            if d + L < best.get(m, 1e18): best[m] = d + L; prev[m] = n; heapq.heappush(pq, (d + L, m))
    out = [b]
    while out[-1] != a: out.append(prev[out[-1]])
    return [list(nodepos[n]) for n in out[::-1]]
# Rajahmundry's north edge (where this region meets the town model) along the main network...
town = nearest_node(60.0, -340.0)
main = component(town)
goal = nearest_node(*poi['boarding'])
last = component(goal)
if goal in main:
    road_leg, gap = dijkstra(town, goal), 0.0
else:
    # ...the roads to the boarding point aren't joined to it in OSM: bridge the shortest gap
    a, b = min(((m, n) for m in main for n in last if abs(nodepos[m][0] - nodepos[n][0]) < 80 and abs(nodepos[m][1] - nodepos[n][1]) < 80),
               key=lambda mn: math.dist(nodepos[mn[0]], nodepos[mn[1]]))
    gap = math.dist(nodepos[a], nodepos[b]) * M
    road_leg = dijkstra(town, a) + dijkstra(b, goal)
print('road leg gap in OSM (m)', round(gap))
thin = [road_leg[0]]
for p in road_leg[1:]:
    if math.dist(p, thin[-1]) >= 6: thin.append(p)
thin.append(road_leg[-1])

def simplify(pts, tol):
    if len(pts) < 3: return pts
    a, b = np.array(pts[0]), np.array(pts[-1]); ab = b - a; L = np.linalg.norm(ab) or 1e-9
    d = [abs(ab[0] * (p[1] - a[1]) - ab[1] * (p[0] - a[0])) / L for p in pts[1:-1]]
    i = int(np.argmax(d)) + 1
    if d[i - 1] > tol: return simplify(pts[:i + 1], tol)[:-1] + simplify(pts[i:], tol)
    return [pts[0], pts[-1]]
roads = []
for c, ns in ways:
    if c > 1: continue
    pts = [nodepos[n] for n in ns]
    if max(p[1] for p in pts) > Z1 + 5: continue            # the town model has these
    roads.append({'c': c, 'p': [list(p) for p in simplify(pts, 1.5)]})

data = {
    'mask': {'png': base64.b64encode(buf.getvalue()).decode(), 'x0': X0, 'x1': X1, 'z0': Z0, 'z1': Z1, 'w': W, 'h': H},
    'roads': roads, 'roadLeg': thin, 'boat': boat, 'places': places, 'peaks': peaks, 'dams': dams, 'poi': poi,
}
s = json.dumps(data, separators=(',', ':'))
open('papi.js', 'w').write('// The Godavari upriver to Papikondalu, from OpenStreetMap (ODbL). Generated by tools/gen_papi.py\nconst PAPI = ' + s + ';\n')
blen = sum(math.dist(a, b) for a, b in zip(boat, boat[1:])) * M / 1000
rlen = sum(math.dist(a, b) for a, b in zip(thin, thin[1:])) * M / 1000
print('bytes', len(s), 'roads', len(roads), 'peaks', len(peaks), 'places', len(places), 'dams', len(dams), 'mask', W, H)
print('boat route km', round(blen, 1), 'points', len(boat), ' road leg km', round(rlen, 1), 'points', len(thin))
print('poi', poi)
print('water fraction', round(water.mean(), 3))
prev_img = rgb.copy()
for x, z in boat:
    i, j = px(x, z); prev_img[max(0, j - 1):j + 2, max(0, i - 1):i + 2] = (255, 0, 0)
for x, z in thin:
    i, j = px(x, z)
    if 0 <= i < W and 0 <= j < H: prev_img[max(0, j - 1):j + 2, max(0, i - 1):i + 2] = (255, 160, 0)
Image.fromarray(prev_img).save('papi_preview.png')
