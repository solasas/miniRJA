"""Turn OpenStreetMap extracts (r3.json roads/rail, r4.json water, r2.json POIs)
into a compact JS data block for the Rajahmundry model.

Projection: local equirectangular around (17.0 N, 81.77 E), 1 model unit = 15 m.
x grows east, z grows south (north = -z), matching the three.js scene.
"""
import json, math, base64, io, heapq
from collections import defaultdict
import numpy as np
from PIL import Image, ImageFilter

LAT0, LON0, M = 17.0, 81.77, 15.0
KX = 111320 * math.cos(math.radians(LAT0)) / M
KZ = 110574 / M
def P(lat, lon): return (round((lon - LON0) * KX, 2), round(-(lat - LAT0) * KZ, 2))

r3 = json.load(open('r3.json'))
r4 = json.load(open('r4.json'))

# ---------------- water mask ----------------
X0, X1, Z0, Z1 = -390.0, 390.0, -330.0, 520.0
RES = 1.5
W, H = int((X1 - X0) / RES), int((Z1 - Z0) / RES)

def sources():
    out = []
    for e in r4['elements']:
        t = e.get('tags', {})
        if e['type'] == 'relation' and t.get('water') == 'river':
            segs = []
            for m in e['members']:
                g = m.get('geometry') or []
                for a, b in zip(g, g[1:]):
                    if a and b: segs.append((P(a['lat'], a['lon']), P(b['lat'], b['lon'])))
            out.append(segs)
        elif e['type'] == 'way' and e['id'] == 97471715:
            g = e['geometry']
            out.append([(P(a['lat'], a['lon']), P(b['lat'], b['lon'])) for a, b in zip(g, g[1:]) if a and b])
    return out

mask = np.zeros((H, W), dtype=np.uint8)
xs = X0 + (np.arange(W) + 0.5) * RES
for segs in sources():
    S = np.array([[a[0], a[1], b[0], b[1]] for a, b in segs])
    for j in range(H):
        z = Z0 + (j + 0.5) * RES
        za, zb = S[:, 1], S[:, 3]
        hit = ((za <= z) & (zb > z)) | ((zb <= z) & (za > z))
        if not hit.any(): continue
        s = S[hit]
        t = (z - s[:, 1]) / (s[:, 3] - s[:, 1])
        cx = np.sort(s[:, 0] + t * (s[:, 2] - s[:, 0]))
        cnt = np.searchsorted(cx, xs)
        mask[j] |= (cnt % 2 == 1).astype(np.uint8)
# rows past the data's north/south ends: carry the river on
rows = np.where(mask.sum(1) > 20)[0]
top, bot = rows.min() + 14, rows.max() - 14
mask[:top] = mask[top]; mask[bot + 1:] = mask[bot]
# remove specks (ponds / mis-parity) smaller than a few px
img = Image.fromarray(mask * 255)
img = img.filter(ImageFilter.MedianFilter(5))
water = np.array(img) > 127
sand = np.array(img.filter(ImageFilter.MaxFilter(7))) > 127
R = np.array(Image.fromarray((water * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0)))
G = np.array(Image.fromarray((sand * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)))
B = np.array(Image.fromarray((water * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(7)))
rgb = np.stack([R, G, B], -1).astype(np.uint8)
buf = io.BytesIO(); Image.fromarray(rgb, 'RGB').save(buf, 'PNG', optimize=True)
mask_b64 = base64.b64encode(buf.getvalue()).decode()

def is_water(x, z):
    i, j = int((x - X0) / RES), int((z - Z0) / RES)
    if 0 <= i < W and 0 <= j < H: return bool(water[j, i])
    return False

# east / west bank of the main river per z row (town side is east)
bank_e, bank_w = [], []
for j in range(H):
    cols = np.where(water[j])[0]
    if len(cols) == 0: bank_e.append(None); bank_w.append(None); continue
    bank_e.append(round(X0 + (cols.max() + 1) * RES, 1)); bank_w.append(round(X0 + cols.min() * RES, 1))

# ---------------- roads ----------------
nodepos, wayinfo = {}, []
for e in r3['elements']:
    t = e.get('tags', {})
    if e['type'] != 'way' or 'highway' not in t or t['highway'] not in ('trunk', 'primary', 'secondary', 'tertiary'): continue
    ids = e['nodes']; g = e['geometry']
    for nid, p in zip(ids, g): nodepos[nid] = P(p['lat'], p['lon'])
    wayinfo.append((e['id'], t, ids))
use = defaultdict(int)
for _, _, ids in wayinfo:
    for k, n in enumerate(ids): use[n] += 2 if k in (0, len(ids) - 1) else 1
CLS = {'trunk': 0, 'primary': 0, 'secondary': 1, 'tertiary': 2}
edges = []   # (a, b, cls, [nodes], bridge, name)
for wid, t, ids in wayinfo:
    start = 0
    for k in range(1, len(ids)):
        if k == len(ids) - 1 or use[ids[k]] >= 2:
            edges.append([ids[start], ids[k], CLS[t['highway']], ids[start:k + 1], t.get('bridge') == 'yes', t.get('name', '')])
            start = k
node_index = {}
def ni(n):
    if n not in node_index: node_index[n] = len(node_index)
    return node_index[n]

# heights: the Godavari road-cum-rail bridge deck, ramping down on its approaches
RB_DECK, RAMP = 9.0, 30.0
height = defaultdict(float)
adj = defaultdict(list)
for k, (a, b, c, ns, br, name) in enumerate(edges):
    L = sum(math.dist(nodepos[p], nodepos[q]) for p, q in zip(ns, ns[1:]))
    adj[a].append((b, k, L)); adj[b].append((a, k, L))
deck_nodes = set()
seed_edges = [k for k, e in enumerate(edges) if e[4] and ('Godavari Bridge' in e[5] or 'Road cum Railway' in e[5])]
stack = [n for k in seed_edges for n in (edges[k][0], edges[k][1])]
seen_e = set(seed_edges)
for k in seed_edges: deck_nodes.update(edges[k][3])
# follow connected bridge=yes approach viaducts at deck height
while stack:
    n = stack.pop()
    for m, k, L in adj[n]:
        if k in seen_e or not edges[k][4]: continue
        seen_e.add(k); deck_nodes.update(edges[k][3]); stack.append(m)
for n in deck_nodes: height[n] = RB_DECK
# ramp down from deck-edge nodes along everything else (Dijkstra by distance)
pq = [(0.0, n) for n in deck_nodes]
dist = {n: 0.0 for n in deck_nodes}
heapq.heapify(pq)
while pq:
    d, n = heapq.heappop(pq)
    if d > dist.get(n, 1e9) or d > RAMP: continue
    for m, k, L in adj[n]:
        if k in seen_e: continue
        # walk the edge's inner nodes so ramps follow its shape
        ns = edges[k][3] if edges[k][0] == n else edges[k][3][::-1]
        acc = d
        for p, q in zip(ns, ns[1:]):
            acc += math.dist(nodepos[p], nodepos[q])
            if acc < dist.get(q, 1e9):
                dist[q] = acc
                height[q] = max(height[q], RB_DECK * max(0.0, 1 - acc / RAMP))
        if acc < RAMP: heapq.heappush(pq, (acc, ns[-1]))

def simplify(pts, tol):
    if len(pts) < 3: return pts
    a, b = np.array(pts[0][:2]), np.array(pts[-1][:2])
    ab = b - a; L = np.linalg.norm(ab) or 1e-9
    dmax, idx = 0, 0
    for i in range(1, len(pts) - 1):
        d = abs(np.cross(ab, np.array(pts[i][:2]) - a)) / L
        if d > dmax: dmax, idx = d, i
    if dmax > tol: return simplify(pts[:idx + 1], tol)[:-1] + simplify(pts[idx:], tol)
    return [pts[0], pts[-1]]

out_edges = []
for a, b, c, ns, br, name in edges:
    pts = [(nodepos[n][0], nodepos[n][1], round(height[n], 2)) for n in ns]
    if any(h > 0 for _, _, h in pts): pts = pts           # keep ramps detailed
    else: pts = simplify(pts, 0.25)
    L = sum(math.dist(p[:2], q[:2]) for p, q in zip(pts, pts[1:]))
    if L < 0.5: continue
    out_edges.append({'a': ni(a), 'b': ni(b), 'c': c, 'p': [[p[0], p[1]] for p in pts], 'h': [p[2] for p in pts],
                      'br': 1 if (br and any(h > 0 for _, _, h in pts)) else 0})

# ---------------- rail ----------------
rnode, radj, rways = {}, defaultdict(list), []
for e in r3['elements']:
    t = e.get('tags', {})
    if e['type'] != 'way' or t.get('railway') not in ('rail', 'abandoned', 'disused'): continue
    for nid, p in zip(e['nodes'], e['geometry']): rnode[nid] = P(p['lat'], p['lon'])
    rways.append((e['id'], t, e['nodes']))
    if t.get('railway') == 'rail':
        for p, q in zip(e['nodes'], e['nodes'][1:]):
            L = math.dist(rnode[p], rnode[q]); radj[p].append((q, L)); radj[q].append((p, L))
def nearest_rnode(lat, lon):
    x, z = P(lat, lon)
    return min((n for n in radj), key=lambda n: math.dist(rnode[n], (x, z)))
def rpath(*waypoints):
    nodes = [nearest_rnode(*w) for w in waypoints]
    path = [nodes[0]]
    for s, t in zip(nodes, nodes[1:]):
        prev, dist2, pq = {}, {s: 0}, [(0, s)]
        while pq:
            d, n = heapq.heappop(pq)
            if n == t: break
            if d > dist2[n]: continue
            for m, L in radj[n]:
                if d + L < dist2.get(m, 1e18): dist2[m] = d + L; prev[m] = n; heapq.heappush(pq, (d + L, m))
        seg = [t]
        while seg[-1] != s: seg.append(prev[seg[-1]])
        path += seg[::-1][1:]
    return [list(rnode[n]) for n in path]

ARCH_W, ARCH_E = P(17.0083, 81.7412), P(17.0075, 81.7671)
HAV_W, HAV_E = P(17.0078, 81.7412), P(17.0070, 81.7671)
RR_W, RR_E = P(16.9982, 81.7425), P(16.9972, 81.7691)        # road deck ends
RRR_W, RRR_E = P(16.9981, 81.7424), P(16.9969, 81.7695)      # rail ends
RJY = (16.9840, 81.7840)
trainA = rpath((17.0080, 81.7320), (17.0083, 81.7412), (17.0075, 81.7671), (17.0070, 81.7713), RJY, (16.9700, 81.7930))
trainB = rpath((17.0011, 81.7372), (16.9981, 81.7424), (16.9969, 81.7695), (16.9905, 81.7782), RJY, (16.9700, 81.7930))

rails_out = []
for wid, t, ns in rways:
    if t.get('railway') != 'rail': continue
    pts = [rnode[n] for n in ns]
    mid = pts[len(pts) // 2]
    L = sum(math.dist(p, q) for p, q in zip(pts, pts[1:]))
    if t.get('bridge') == 'yes' and L > 40: continue       # the river crossings are modelled as bridges
    rails_out.append([list(p) for p in simplify(pts, 0.25)])

# ---------------- misc ----------------
kambala = None
for e in r4['elements']:
    if e['type'] == 'way' and e['id'] == 205587271:
        kambala = [list(P(p['lat'], p['lon'])) for p in e['geometry']]
runway = terminal = None
for e in r3['elements']:
    t = e.get('tags', {})
    if t.get('aeroway') == 'runway': runway = [list(P(p['lat'], p['lon'])) for p in (e['geometry'][0], e['geometry'][-1])]
    if t.get('aeroway') == 'terminal': terminal = [list(P(p['lat'], p['lon'])) for p in e['geometry']]

POI = {
    'pushkar': P(17.0084, 81.7669), 'kotilingeswara': P(17.0226, 81.7689), 'saraswathi': P(16.9948, 81.7709),
    'gowthami': P(16.9900, 81.7765), 'kambala': P(17.0132, 81.7794), 'devichowk': P(17.0097, 81.7761),
    'godavariStn': P(17.0070, 81.7713), 'rjyStn': P(*RJY), 'kotipalli': P(16.9937, 81.7758),
    'gokavaram': P(17.0099, 81.7720), 'kovvur': P(17.0177, 81.7314), 'cotton': P(17.0094, 81.7409),
    'airport': P(17.1050, 81.8181), 'kotagummamGuess': P(17.0068, 81.7692), 'kotagummam': (1.4, -46.09),
}
BARRAGE = (P(16.9370, 81.7820), P(16.9350, 81.7330))

data = {
    'proj': {'lat0': LAT0, 'lon0': LON0, 'm': M},
    'mask': {'png': mask_b64, 'x0': X0, 'x1': X1, 'z0': Z0, 'z1': Z1, 'w': W, 'h': H},
    'bank': {'z0': Z0 + RES / 2, 'dz': RES, 'e': bank_e, 'w': bank_w},
    'nodes': len(node_index), 'roads': out_edges, 'rails': rails_out, 'trainA': trainA, 'trainB': trainB,
    'arch': [ARCH_W, ARCH_E], 'havelock': [HAV_W, HAV_E], 'roadRail': [RR_W, RR_E], 'roadRailRail': [RRR_W, RRR_E],
    'barrage': BARRAGE, 'poi': POI, 'kambala': kambala, 'runway': runway, 'terminal': terminal,
}
s = json.dumps(data, separators=(',', ':'))
open('data.js', 'w').write('const MAP = ' + s + ';\n')
print('bytes', len(s), 'roads', len(out_edges), 'nodes', len(node_index), 'rails', len(rails_out),
      'trainA', len(trainA), 'trainB', len(trainB), 'mask', W, H, 'png', len(mask_b64))
print('deck nodes', len(deck_nodes), 'ramped', sum(1 for n, h in height.items() if 0 < h < RB_DECK))
for k, v in POI.items(): print(k, v, 'water' if is_water(*v) else '')
for nm, (a, b) in [('arch', (ARCH_W, ARCH_E)), ('rr', (RR_W, RR_E))]:
    print(nm, a, b, 'len', round(math.dist(a, b), 1))
Image.fromarray(rgb, 'RGB').save('mask_preview.png')
deg = defaultdict(int)
for e in out_edges: deg[e['a']] += 1; deg[e['b']] += 1
inv = {v: k for k, v in node_index.items()}
g = POI['kotagummamGuess']
js = sorted(((math.dist(nodepos[inv[i]], g), i, nodepos[inv[i]], d) for i, d in deg.items() if d >= 3))[:5]
print('junctions near kotagummam guess', js)
names = defaultdict(set)
for a, b, c, ns, br, name in edges:
    for n in ns:
        if math.dist(nodepos[n], g) < 25: names[name].add(nodepos[n])
for k, v in names.items(): print(' road near:', k or '(unnamed)', sorted(v)[:3])

