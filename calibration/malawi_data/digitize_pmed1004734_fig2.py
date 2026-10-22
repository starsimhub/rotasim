"""Digitize Fig 2B and Fig 2D of PLOS Med 10.1371/journal.pmed.1004734
(Malawi ROTAHOST: maternal rotavirus IgG at 6 wk vs post-Rotarix IgA at 14 wk).
Usage: python digitize_pmed1004734_fig2.py [path/to/journal.pmed.1004734.pdf]
Writes pmed1004734_fig2b_points.csv and pmed1004734_fig2d_group_counts.csv here.
See README.md for method and caveats. Axis calibration constants below were read
off the page-8 figure image (display px of a 1726-wide render; S rescales to native)."""
import sys, pathlib, io
import numpy as np, pandas as pd
import pymupdf
from PIL import Image
from scipy import ndimage as ndi

HERE = pathlib.Path(__file__).resolve().parent
PDF = sys.argv[1] if len(sys.argv) > 1 else str(pathlib.Path.home() / 'Downloads' / 'journal.pmed.1004734.pdf')
LOG10_FLOOR = np.log10(5.0)   # IgA assay floor 5 IU/ml (seropositive >= 7 IU/ml)
N_INFANTS = 84

doc = pymupdf.open(PDF)
xref = doc[7].get_images(full=True)[0][0]
pix = pymupdf.Pixmap(doc, xref)
if pix.n > 4:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
img = Image.open(io.BytesIO(pix.tobytes('png'))).convert('RGB')
im = np.array(img).astype(int)
S = im.shape[1] / 1726.0


def crop(x0, x1, y0, y1):
    box = [int(v * S) for v in (x0, x1, y0, y1)]
    return box, im[box[2]:box[3], box[0]:box[1]]


# ---- Fig 2B: black dots; x = log10 IgG (3 at 1175, 4 at 1423 display px), y = log10 IgA (0.5 at 911, 1.0 at 697)
(bx0, bx1, by0, by1), sub = crop(945, 1718, 57, 912)
dark = sub.max(axis=2) < 70
tx0, tx1, ty0, ty1 = [int(v * S) for v in (975, 1318, 98, 145)]   # mask the R/p annotation text
dark[ty0 - by0:ty1 - by0, tx0 - bx0:tx1 - bx0] = False
lab, n = ndi.label(dark)
areas = ndi.sum(dark, lab, range(1, n + 1)); cms = ndi.center_of_mass(dark, lab, range(1, n + 1))
sl = ndi.find_objects(lab)
xval = lambda c: 3 + ((c + bx0) / S - 1175) / (1423 - 1175)
yval = lambda r: 0.5 + (911 - (r + by0) / S) / (911 - 697) * 0.5
comps = [dict(x=xval(cms[i][1]), y=yval(cms[i][0]), area=areas[i],
              w=sl[i][1].stop - sl[i][1].start, h=sl[i][0].stop - sl[i][0].start) for i in range(n)]
up = [c for c in comps if c['y'] >= 0.75 and c['area'] >= 90]            # clean above-floor dots
frag = [(3.80, 1.05), (3.88, 1.045), (3.13, 1.18)]                       # dots split by the regression line (hand-merged)
pts = [(c['x'], c['y'], 'detected') for c in up] + [(x, y, 'detected_merged_fragment') for x, y in frag]
fl = [c for c in comps if c['y'] < 0.75]
singles = [c for c in fl if c['area'] < 140 and c['w'] <= 14 and c['h'] <= 13]
chains = [c for c in fl if c not in singles]
px_per_unit = 248 * S
rng = np.random.default_rng(0)
rows = list(pts) + [(c['x'], LOG10_FLOOR, 'floor_single') for c in singles]
big = [c for c in chains if c['h'] > 13]; wide = [c for c in chains if c['h'] <= 13]
for c in big:
    rows += [(c['x'], LOG10_FLOOR, 'floor_chain_allocated')] * 2
need = N_INFANTS - len(rows)
W = np.array([c['w'] for c in wide], float)
k = np.maximum(np.round(W / W.sum() * need).astype(int), 1)
while k.sum() != need:
    k[np.argmax(W / k)] += 1 if k.sum() < need else -1
for c, kk in zip(wide, k):
    half = (c['w'] - 13) / 2 / px_per_unit
    xs = rng.uniform(c['x'] - half, c['x'] + half, kk) if kk > 1 else [c['x']]
    rows += [(x, LOG10_FLOOR, 'floor_chain_allocated') for x in xs]
b = pd.DataFrame(rows, columns=['log10_IgG_wk6', 'log10_IgA_wk14', 'placement'])
assert len(b) == N_INFANTS, len(b)
b.to_csv(HERE / 'pmed1004734_fig2b_points.csv', index=False)

# ---- Fig 2D: coloured dots by IgG group; y = log10 IgA (0 at 1885, 3 at 1166 display px). Small
# boxplot-outlier markers are removed by morphological opening (they duplicate jittered points).
(dx0, dx1, dy0, dy1), subd = crop(932, 1718, 1058, 1918)
f = subd / 255.0
mx, mn = f.max(2), f.min(2); d = mx - mn + 1e-9
r, g, bl = f[..., 0], f[..., 1], f[..., 2]
hue = np.where(mx == r, ((g - bl) / d) % 6, np.where(mx == g, (bl - r) / d + 2, (r - g) / d + 4)) * 60
colored = ((mx - mn) / (mx + 1e-9) > 0.45) & (mx > 0.4)
yv = lambda row: ((1885 - (row + dy0) / S) / (1885 - 1166)) * 3
N_GROUP = {'low': 21, 'med': 42, 'high': 21}          # quartile groups of 84 (paper: low = lowest quartile)
HUE = {'low': (190, 250), 'med': (90, 150), 'high': (15, 45)}
SINGLE_AREA_MAX = {'low': 200, 'med': 160, 'high': 220}
out = []
for gname, (a, bb) in HUE.items():
    m = ndi.binary_opening(colored & (hue >= a) & (hue <= bb), structure=np.ones((7, 7)))
    lab, n = ndi.label(m)
    ar = ndi.sum(m, lab, range(1, n + 1)); cm = ndi.center_of_mass(m, lab, range(1, n + 1))
    cs = [(yv(cm[i][0]), ar[i]) for i in range(n)]
    single = np.median([a_ for y_, a_ in cs if y_ > 0.75 and a_ < SINGLE_AREA_MAX[gname]])
    pos = sum(max(1, round(a_ / single)) for y_, a_ in cs if y_ > 0.75)
    out.append(dict(maternal_IgG_group=gname, n=N_GROUP[gname], seropositive_detectable_IgA=pos,
                    seropositive_frac=round(pos / N_GROUP[gname], 3)))
dd = pd.DataFrame(out)
dd.to_csv(HERE / 'pmed1004734_fig2d_group_counts.csv', index=False)
print(dd.to_string(index=False))
print('Fig 2B above-floor points:', int((b.log10_IgA_wk14 > 0.75).sum()), 'of', len(b))
