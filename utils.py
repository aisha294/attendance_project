"""Shared project functions: ROI, digit separation, preprocessing, Logistic Regression (OvA), roster matching."""
import cv2, numpy as np, pandas as pd

# ---------------------------------------------------------------- Constants
CW, CH = 856, 540                 # size of the rectified card (used for testing on full images only)
BAND = (280, 620, 320, 415)       # x1,x2,y1,y2 : region of the code line on the rectified card
NDIG = 16                         # length of the student code

# ---------------------------------------------------------------- Section 1: ROI
def crop_roi(frame, x1, y1, x2, y2):
    """ROI by NumPy slicing"""
    return frame[y1:y2, x1:x2]

# ---------------------------------------------------------------- Sections 2/3: image preprocessing
def binarize(gray, k=3, bg_k=31, morph=False):
    """Gray -> GaussianBlur -> (background subtraction) -> Otsu -> (optional Erosion/Dilation)"""
    g = cv2.GaussianBlur(gray, (k, k), 0)
    bg = cv2.medianBlur(g, bg_k | 1)
    ink = cv2.normalize(cv2.subtract(bg, g), None, 0, 255, cv2.NORM_MINMAX)
    _, b = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if morph:
        b = cv2.dilate(cv2.erode(b, np.ones((2, 2), np.uint8)), np.ones((2, 2), np.uint8))
    return b

def ink_image(gray):
    """Ink image (dark = bright) after background subtraction: useful for blurry images"""
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.subtract(cv2.medianBlur(g, 31 | 1), g).astype(np.float32)

# ---------------------------------------------------------------- Section 1: digit separation by projection
def text_rows(b):
    rows = np.convolve((b > 0).sum(1).astype(float), np.ones(5) / 5, 'same')
    on = rows > 0.25 * rows.max()
    best, s = (0, 0, 0), None
    for y, v in enumerate(list(on) + [False]):
        if v and s is None: s = y
        if not v and s is not None:
            if y - s > best[0]: best = (y - s, s, y)
            s = None
    return best[1], best[2]

def column_profile(b_line):
    """Sum of white pixels in each column (NumPy)"""
    return (b_line > 0).sum(axis=0)

def digit_edges(b, ya, yb):
    """Digit boundaries: empty columns = gaps. If the separation is not reliable, split evenly (fixed-pitch font)."""
    prof = column_profile(b[ya:yb])
    idx = np.where(prof > 0.1 * max(yb - ya, 1))[0]
    if len(idx) == 0: return None, False
    h = max(yb - ya, 1); xl = xr = idx[0]
    for x in idx[1:]:                       # merge small gaps and stop at the gap before the colon ":"
        if x - xr <= 0.45 * h: xr = x
        else: break
    ratio = (xr - xl + 1) / h
    ok = 8.0 <= ratio <= 13.5
    if not ok: xr = xl + int(10.7 * h)
    # gap-based segments (kept for inspection; the equal split below is what is used)
    on = prof[xl:xr + 1] > 0.1 * h
    segs, s = [], None
    for x, v in enumerate(list(on) + [False]):
        if v and s is None: s = x
        if not v and s is not None: segs.append((s + xl, x + xl)); s = None
    return np.linspace(xl, xr + 1, NDIG + 1), ok

def cell_to_28(cell):
    c = cv2.resize(cell, (28, 28), interpolation=cv2.INTER_AREA)
    return (c / (c.max() + 1e-6) * 255).astype(np.uint8)

def segment_digits(roi_bgr):
    """ROI -> (16 images of 28x28, ok). ok=False means the text line is unclear / the fallback split was used."""
    g = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    b = binarize(g)
    ya, yb = text_rows(b)
    ya = max(ya - 1, 0); yb = min(yb + 1, b.shape[0])
    if yb - ya < 8: return np.zeros((NDIG, 28, 28), np.uint8), False
    edges, ok = digit_edges(b, ya, yb)
    if edges is None: return np.zeros((NDIG, 28, 28), np.uint8), False
    n = ink_image(g); out = []
    pad = 2
    for i in range(NDIG):
        a = max(int(round(edges[i])) - pad, 0); c = min(int(round(edges[i + 1])) + pad, n.shape[1])
        cell = n[ya:yb, a:c]
        out.append(cell_to_28(cell) if cell.size and cell.shape[1] >= 3 else np.zeros((28, 28), np.uint8))
    return np.array(out, np.uint8), ok

def sharpness(roi_bgr):
    """Laplacian variance: low value = blurry image"""
    return float(cv2.Laplacian(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())

# ---------------------------------------------------------------- Card detection (for testing on full images only)
def order_pts(p):
    p = np.asarray(p, np.float32).reshape(4, 2)
    s = p.sum(1); d = np.diff(p, axis=1).ravel()
    return np.float32([p[s.argmin()], p[d.argmin()], p[s.argmax()], p[d.argmax()]])

def _best_hull(m, A):
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, bs = None, 0
    for c in cs:
        a = cv2.contourArea(c)
        if a < 0.06 * A or a > 0.8 * A: continue
        hull = cv2.convexHull(c); rect = cv2.minAreaRect(hull)
        fill = cv2.contourArea(hull) / max(rect[1][0] * rect[1][1], 1)
        ar = max(rect[1]) / max(min(rect[1]), 1)
        if 1.25 < ar < 2.0 and fill > 0.8 and fill ** 8 * a > bs: bs, best = fill ** 8 * a, hull
    return best, bs

def card_quad(bgr):
    """Looks for the card (white rectangle) using several channels and picks the best candidate."""
    h, w = bgr.shape[:2]; sc = 640 / w
    small = cv2.resize(bgr, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    A = small.shape[0] * small.shape[1]
    wht = cv2.GaussianBlur(small.min(axis=2), (7, 7), 0)               # whiteness
    sat = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1], (7, 7), 0)
    cands = []
    _, m1 = cv2.threshold(wht, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU); cands.append(m1)
    _, m2 = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU); cands.append(m2)
    for t in (170, 150, 130):
        cands.append(((wht > t) * 255).astype(np.uint8))
    best, bs = None, 0
    for m in cands:
        hull, sc_ = _best_hull(m, A)
        if hull is not None and sc_ > bs: bs, best = sc_, hull
    if best is None: return None
    peri = cv2.arcLength(best, True); quad = None
    for eps in (0.02, 0.03, 0.04, 0.05):
        ap = cv2.approxPolyDP(best, eps * peri, True)
        if len(ap) == 4: quad = ap.reshape(4, 2); break
    if quad is None: quad = cv2.boxPoints(cv2.minAreaRect(best))
    return order_pts(quad / sc)

def warp_card(bgr, quad):
    M = cv2.getPerspectiveTransform(np.float32(quad), np.float32([[0, 0], [CW, 0], [CW, CH], [0, CH]]))
    return cv2.warpPerspective(bgr, M, (CW, CH), flags=cv2.INTER_AREA)

def card_roi_from_full_image(bgr, quad=None):
    quad = card_quad(bgr) if quad is None else quad
    if quad is None: return None
    x1, x2, y1, y2 = BAND
    return warp_card(bgr, quad)[y1:y2, x1:x2]

# ---------------------------------------------------------------- Sections 6/7: Logistic Regression One-vs-All
def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -30, 30)))
def add_bias(X): return np.hstack([np.ones((len(X), 1), np.float32), X.astype(np.float32)])

def train_ova(X, y, lr=0.3, iters=1000, lam=1e-4, K=10, batch=4096, momentum=0.9, Xv=None, yv=None, log=250, seed=0):
    """10 binary classifiers (each digit vs the rest) trained with Gradient Descent (mini-batch + momentum)."""
    Xb = add_bias(X); n, d = Xb.shape
    W = np.zeros((d, K), np.float32); V = np.zeros_like(W)
    Y = np.eye(K, dtype=np.float32)[y]; rng = np.random.default_rng(seed); hist = []
    for it in range(1, iters + 1):
        idx = rng.integers(0, n, batch); xb = Xb[idx]
        P = sigmoid(xb @ W); G = xb.T @ (P - Y[idx]) / batch; G[1:] += lam * W[1:]
        V = momentum * V - lr * G; W += V
        if it % log == 0:
            loss = -np.mean(Y[idx] * np.log(P + 1e-9) + (1 - Y[idx]) * np.log(1 - P + 1e-9))
            msg = f"iter {it:5d}  loss {loss:.4f}"
            if Xv is not None: msg += f"  val acc {(predict(W, Xv) == yv).mean():.4f}"
            print(msg); hist.append((it, loss))
    return W

def predict_proba(W, X): return sigmoid(add_bias(X) @ W)
def predict(W, X): return predict_proba(W, X).argmax(1)

# ---------------------------------------------------------------- Roster sheet and safeguards
def decode_code(P, roster_codes=None):
    """P: [16,10] probabilities. Returns (raw code, nearest roster code, margin/confidence)."""
    raw = ''.join(str(i) for i in P.argmax(1))
    if roster_codes is None: return raw, None, float(P.max(1).mean())
    R = np.array([[int(c) for c in code] for code in roster_codes])        # [N,16]
    logp = np.log(P / P.sum(1, keepdims=True) + 1e-6)                      # [16,10]
    scores = logp[np.arange(NDIG)[None, :], R].sum(1)                      # [N]
    order = np.argsort(-scores); best = order[0]
    margin = float(scores[best] - scores[order[1]])
    return raw, roster_codes[best], margin

# ---------------------------------------------------------------- Roster sheet and safeguards (plain Python)
import os, datetime as _dt
MARGIN_MIN = 10.0        # minimum log-prob gap between the nearest roster code and the second nearest
STABLE_FRAMES = 3        # the same code must be read in N consecutive frames (live)

LIVE_ROI_SIZE = (BAND[1] - BAND[0], BAND[3] - BAND[2])   # (340, 95) same size as the training ROI
PRESENT_LABEL = "Present"   # The value written in the attendance sheet.

def load_roster(path):
    df = pd.read_csv(path, dtype=str, encoding='utf-8-sig')
    return df

def load_model(path):
    return np.load(path)['W']

def recognize_roi(roi_bgr, W, roster_codes):
    """ROI -> decision. Resizes the ROI to the training size first."""
    roi = cv2.resize(roi_bgr, LIVE_ROI_SIZE, interpolation=cv2.INTER_AREA)
    digits, ok = segment_digits(roi)
    P = predict_proba(W, digits.reshape(NDIG, -1) / 255.)
    raw, near, margin = decode_code(P, roster_codes)
    return dict(raw=raw, code=near, margin=margin, line_ok=ok, accepted=bool(ok and margin >= MARGIN_MIN), digits=digits)

class AttendanceBook:
    """Reads the roster (CSV), matches the code, and writes PRESENT_LABEL with protection against duplicates and weak readings."""
    def __init__(self, roster_csv, out_csv):
        self.roster = load_roster(roster_csv)
        self.codes = self.roster.code.tolist()
        self.out_csv = out_csv
        if os.path.exists(out_csv):
            self.sheet = pd.read_csv(out_csv, dtype=str, encoding='utf-8-sig').fillna('')
        else:
            self.sheet = self.roster.copy(); self.sheet['status'] = ''; self.sheet['time'] = ''
        self._last, self._count = None, 0

    def save(self):
        self.sheet.to_csv(self.out_csv, index=False, encoding='utf-8-sig')

    def mark(self, code):
        """-> ('present'|'duplicate'|'unknown', student row)"""
        m = self.sheet.code == code
        if not m.any(): return 'unknown', None
        i = self.sheet.index[m][0]
        if self.sheet.at[i, 'status'] == PRESENT_LABEL: return 'duplicate', self.sheet.loc[i]
        self.sheet.at[i, 'status'] = PRESENT_LABEL
        self.sheet.at[i, 'time'] = _dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.save(); return 'present', self.sheet.loc[i]

    def feed(self, result):
        """Receives the recognize_roi result of every frame; records attendance only if the reading is accepted and stable."""
        if not result['accepted']:
            self._last, self._count = None, 0; return 'low_confidence', None
        if result['code'] == self._last: self._count += 1
        else: self._last, self._count = result['code'], 1
        if self._count < STABLE_FRAMES: return 'waiting', None
        self._count = 0
        return self.mark(result['code'])

# ---------------------------------------------------------------- Section 2: Augmentation
def augment_digit(img, rng):
    """rotation + scale + translation + brightness/contrast on a 28x28 digit image"""
    M = cv2.getRotationMatrix2D((14, 14), rng.uniform(-8, 8), rng.uniform(0.9, 1.1))
    M[:, 2] += rng.uniform(-2, 2, 2)
    o = cv2.warpAffine(img, M, (28, 28)).astype(np.float32)
    o = o * rng.uniform(0.6, 1.3) + rng.uniform(-10, 10)
    return np.clip(o, 0, 255).astype(np.uint8)

def augment_dataset(X, y, times=3, seed=0):
    rng = np.random.default_rng(seed)
    XA = [X] + [np.array([augment_digit(i, rng) for i in X]) for _ in range(times)]
    return np.concatenate(XA), np.concatenate([y] * (times + 1))

def load_digits(split, folder='data/digits'):
    d = np.load(f'{folder}/{split}.npz')
    return d['X'], d['y'], d['image']

def build_digit_dataset(split, data_dir='data'):
    """Reads the split's Excel file, crops the ROI with the quad and separates 16 digits per card"""
    df = pd.read_excel(f'{data_dir}/excel/{split}.xlsx', dtype={'code': str})
    X, Y, I = [], [], []
    for _, r in df.iterrows():
        quad = np.array(r.quad.split(), np.float32).reshape(4, 2)
        im = cv2.imread(f'{data_dir}/images/{split}/{r.image}')
        dg, ok = segment_digits(card_roi_from_full_image(im, quad))
        X.append(dg); Y += [int(c) for c in r.code]; I += [r.image] * NDIG
    return np.concatenate(X), np.array(Y), np.array(I)

# ---------------------------------------------------------------- Testing on the dedicated test split (no camera)
def make_test_roster(students_csv, test_xlsx, out_csv):
    """Roster used for testing = real student roster + the codes of the test cards (placeholder names).
    The test cards are random codes that are not in students.csv, so they are added as extra students."""
    stu = load_roster(students_csv)[['code', 'name', 'name_en']]
    t = pd.read_excel(test_xlsx, dtype={'code': str})
    extra = pd.DataFrame({'code': t.code.unique()})
    extra['name'] = ['Test Student %03d' % (i + 1) for i in range(len(extra))]
    extra['name_en'] = extra['name']
    ros = pd.concat([stu, extra[~extra.code.isin(stu.code)]], ignore_index=True)
    ros.to_csv(out_csv, index=False, encoding='utf-8-sig')
    return ros

def card_roi_for_row(row, split, data_dir='data', use_gt_quad=True):
    """ROI of one test card. use_gt_quad=True: corners from the Excel sheet (like a card aligned in the guide
    rectangle). use_gt_quad=False: corners found automatically with card_quad (no labels used)."""
    im = cv2.imread(f'{data_dir}/images/{split}/{row.image}')
    quad = np.array(row.quad.split(), np.float32).reshape(4, 2) if use_gt_quad else None
    return card_roi_from_full_image(im, quad)

def evaluate_split(split, W, roster_codes, data_dir='data', use_gt_quad=True):
    """Runs the whole recognition pipeline on every card of a split and returns one row per card."""
    df = pd.read_excel(f'{data_dir}/excel/{split}.xlsx', dtype={'code': str})
    rows = []
    for r in df.itertuples():
        roi = card_roi_for_row(r, split, data_dir, use_gt_quad)
        if roi is None:
            rows.append(dict(image=r.image, true=r.code, raw='', matched='', margin=0.0, accepted=False,
                             detected=False, blur_type=r.blur_type, rot=r.rot)); continue
        res = recognize_roi(roi, W, roster_codes)
        rows.append(dict(image=r.image, true=r.code, raw=res['raw'], matched=res['code'], margin=res['margin'],
                         accepted=res['accepted'], detected=True, blur_type=r.blur_type, rot=r.rot))
    out = pd.DataFrame(rows)
    out['raw_ok'] = out.raw == out.true
    out['match_ok'] = out.matched == out.true
    out['digit_ok'] = [sum(a == b for a, b in zip(x, y)) / NDIG if x else 0.0 for x, y in zip(out.raw, out.true)]
    return out
