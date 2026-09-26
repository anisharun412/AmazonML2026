#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Amazon ML Challenge 2026 - Business Entity Resolution
=====================================================

Runs the whole pipeline top to bottom and writes ./output/matching_results.tsv and
./output/candidate_pairs.tsv.

This file is generated verbatim from the code cells of
`amazon_ml_2026_entity_resolution.ipynb`, in order, so the script and the notebook execute
identical code. Do not hand-edit it; edit the notebook and regenerate.

Usage
-----
    python run.py --data-dir /path/to/student_resource            # full run
    python run.py --data-dir /path/to/student_resource --smoke    # 2-minute plumbing check

Every configuration key is also settable from the environment with an ER_ prefix, e.g.
ER_TOPK=60, ER_MAX_DF=5000, ER_PROFILE=highram.

No external database, API, geocoder or internet data source is consulted anywhere in this
pipeline. The transliteration table is static and hand-written for that reason.
"""

# ============================================================================
# 0. Environment
# ============================================================================
import importlib, subprocess, sys, os

def ensure(mod, pkg=None, optional=False):
    try:
        importlib.import_module(mod); return True
    except ImportError:
        pass
    pkg = pkg or mod
    print(f"installing {pkg} ...")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg],
                       capture_output=True, text=True)
    if r.returncode != 0:
        msg = f"could not install {pkg}: {r.stderr.strip()[-300:]}"
        if optional:
            print("  (optional) " + msg); return False
        raise RuntimeError(msg)
    importlib.invalidate_caches()
    return True

ensure("numpy"); ensure("pandas")
ensure("sklearn", "scikit-learn")
ensure("lightgbm")
HAVE_RF_PKG = ensure("rapidfuzz", optional=True)

for m in ["numpy", "pandas", "sklearn", "lightgbm"]:
    v = getattr(importlib.import_module(m), "__version__", "?")
    print(f"  {m:12} {v}")

# ---- where are we running, and how much RAM is there? -------------------
def _in_colab():
    try:
        import google.colab  # noqa: F401
        return True
    except Exception:
        return False

IN_COLAB  = _in_colab()
IN_KAGGLE = os.path.isdir("/kaggle/input")

def _meminfo():
    try:
        with open("/proc/meminfo") as f:
            mi = {ln.split(":")[0]: int(ln.split()[1]) for ln in f if ":" in ln}
        return mi["MemTotal"] / 1048576.0, mi["MemAvailable"] / 1048576.0
    except Exception:
        return float("nan"), float("nan")

TOTAL_RAM_GB, _AVAIL = _meminfo()

def ram(tag=""):
    # Print resident size and headroom. Call this at every phase boundary: on Colab
    # the kernel dies silently on OOM, so seeing headroom shrink is the only warning.
    try:
        rss = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGESIZE") / 2**30
    except Exception:
        rss = float("nan")
    _, avail = _meminfo()
    print(f"  [ram] {tag:30s} rss={rss:5.1f}G  free={avail:5.1f}G / {TOTAL_RAM_GB:.1f}G", flush=True)

print(f"\ncolab={IN_COLAB}  kaggle={IN_KAGGLE}  RAM={TOTAL_RAM_GB:.1f} GB  cpus={os.cpu_count()}")
ram("after imports")


# ============================================================================
# 0b. Google Drive + data staging (Colab)
# ============================================================================
import glob, zipfile, shutil

DRIVE = None
if IN_COLAB:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        DRIVE = "/content/drive/MyDrive"
    except Exception as e:
        print("Drive mount failed (continuing without it):", e)

def find_data():
    # An already-unzipped tree wins; otherwise unzip the first matching archive.
    for d in ["/kaggle/input/amazon-ml-2026/student_resource",
              "/content/student_resource",
              "./student_resource", "../student_resource",
              "./6ab10eb3b23ba_student_resource/student_resource",
              os.environ.get("ER_DATA_DIR", "") or "./_nonexistent_"]:
        if d and os.path.isdir(os.path.join(d, "dataset", "train")):
            return d
    for pat in ["/kaggle/input/*/student_resource",
                "/content/drive/MyDrive/**/student_resource"]:
        for d in glob.glob(pat, recursive=True):
            if os.path.isdir(os.path.join(d, "dataset", "train")):
                return d
    zips = []
    for pat in ["/content/drive/MyDrive/*student_resource*.zip",
                "/content/drive/MyDrive/**/*student_resource*.zip",
                "/content/*.zip", "./*.zip"]:
        zips += glob.glob(pat, recursive=True)
    for z in zips:
        print(f"unzipping {z} -> /content ...")
        with zipfile.ZipFile(z) as zf:
            zf.extractall("/content")
        for d in glob.glob("/content/**/student_resource", recursive=True) + ["/content"]:
            if os.path.isdir(os.path.join(d, "dataset", "train")):
                return d
    return None

DATA_DIR = find_data()
if DATA_DIR is None:
    raise FileNotFoundError(
        "Could not find the dataset.\n"
        "  Colab: upload student_resource.zip to My Drive, re-run this cell.\n"
        "  Kaggle: add it as a dataset, it lands under /kaggle/input/<slug>/student_resource.\n"
        "  Local: put student_resource/ beside the notebook, or set ER_DATA_DIR.")
print("DATA_DIR =", DATA_DIR)

TRAIN = os.path.join(DATA_DIR, "dataset", "train")
TEST  = os.path.join(DATA_DIR, "dataset", "test")

# Outputs stay local (fast); checkpoints go to Drive (survive a disconnect).
OUT  = "./output";  os.makedirs(OUT, exist_ok=True)
WORK = os.environ.get("ER_WORK") or (
       os.path.join(DRIVE, "amazonml2026_work") if DRIVE else "./work")
os.makedirs(WORK, exist_ok=True)
print("OUT  =", OUT)
print("WORK =", WORK, "(checkpoints survive a disconnect)" if DRIVE else "(local only)")

for f in ["train/train_source1.tsv", "train/train_source2.tsv", "train/train_source3.tsv",
          "train/train_ground_truth.tsv", "test/test_source1.tsv",
          "test/test_source2.tsv", "test/test_source3.tsv"]:
    p = os.path.join(DATA_DIR, "dataset", f)
    print(f"  {'OK  ' if os.path.exists(p) else 'MISS'} {f:34s} "
          f"{os.path.getsize(p)/1e6:8.1f} MB" if os.path.exists(p) else f"  MISS {f}")


# ============================================================================
# 1. Configuration
# ============================================================================
import re, gc, time, math, json, pickle, unicodedata, collections
from pathlib import Path
import numpy as np
import pandas as pd

PROFILES = dict(
    lowram  = dict(N_TRAIN_S1= 60_000, N_VALID_S1=20_000, MAX_TARGETS=  400_000,
                   TOPK=30, CHUNK_S1=2_000, TARGET_SHARD=  700_000),
    kaggle  = dict(N_TRAIN_S1=150_000, N_VALID_S1=40_000, MAX_TARGETS=  800_000,
                   TOPK=40, CHUNK_S1=3_000, TARGET_SHARD=2_000_000),
    highram = dict(N_TRAIN_S1=250_000, N_VALID_S1=60_000, MAX_TARGETS=1_200_000,
                   TOPK=40, CHUNK_S1=4_000, TARGET_SHARD=4_000_000),
)

def pick_profile():
    if TOTAL_RAM_GB >= 40: return "highram"
    if TOTAL_RAM_GB >= 20: return "kaggle"
    return "lowram"

PROFILE = os.environ.get("ER_PROFILE") or pick_profile()
assert PROFILE in PROFILES, f"PROFILE must be one of {list(PROFILES)}"

CFG = dict(
    # Blocking / retrieval
    MAX_DF        = 3000,   # drop tokens appearing in more than this many targets (per country)

    # Training
    NEG_PER_POS   = None,   # None = keep all blocked negatives
    SEED          = 42,

    # Decision
    USE_ADAPTIVE  = True,   # expected-F0.5 greedy vs fixed threshold (section 11 measures both)
    FIXED_THRESH  = 0.50,
    RESOLVE_CONFLICTS = True,

    # Dev switches
    SMOKE         = True,   # <<< START HERE. Set False for the real run.
    RESUME        = True,   # reuse per-country checkpoints in WORK/ instead of recomputing
)
CFG.update(PROFILES[PROFILE])

def _apply_env():
    # Any key can be overridden from the environment, e.g. ER_TOPK=60, ER_SMOKE=0.
    # Handy for sweeping from a second notebook copy without editing this cell.
    for _k in list(CFG):
        _e = os.environ.get("ER_" + _k)
        if _e is None: continue
        _cur = CFG[_k]
        if   isinstance(_cur, bool):  CFG[_k] = _e.strip().lower() in ("1", "true", "yes", "on")
        elif isinstance(_cur, int):   CFG[_k] = int(_e)
        elif isinstance(_cur, float): CFG[_k] = float(_e)
        else:                         CFG[_k] = _e
        print(f"  env override: {_k} = {CFG[_k]}")

_apply_env()                     # so ER_SMOKE is honoured before the smoke defaults apply
if CFG["SMOKE"]:
    CFG.update(N_TRAIN_S1=8_000, N_VALID_S1=4_000, TOPK=25,
               MAX_TARGETS=120_000, TARGET_SHARD=60_000)
_apply_env()                     # ...and again, so an explicit override beats the smoke default

rng = np.random.default_rng(CFG["SEED"])
print(f"PROFILE = {PROFILE}   (RAM {TOTAL_RAM_GB:.1f} GB, SMOKE={CFG['SMOKE']})")
print(json.dumps(CFG, indent=2))
if CFG["SMOKE"]:
    print("\n*** SMOKE MODE: results are meaningless, this only proves the plumbing. ***")
elif PROFILE == "lowram":
    print("\n*** lowram profile: a full run fits, but Colab High-RAM or Kaggle scores better\n"
          "    because N_TRAIN_S1 and TOPK are both capped here. ***")


# ============================================================================
# 2. The metric, implemented exactly
# ============================================================================
def f05_pair(pred: set, gold: set) -> float:
    # Definition form. Singleton handled explicitly per the brief.
    if not gold and not pred: return 1.0
    if not gold or not pred:  return 0.0
    c = len(pred & gold)
    if c == 0: return 0.0
    P = c / len(pred); R = c / len(gold)
    return (1.25 * P * R) / (0.25 * P + R)

def f05_closed(c: int, p: int, g: int) -> float:
    # Closed form: F0.5 = 1.25c / (0.25g + p)
    if g == 0 and p == 0: return 1.0
    if g == 0 or p == 0:  return 0.0
    return 1.25 * c / (0.25 * g + p)

# --- agreement check + the brief's worked example ---
_rs = np.random.default_rng(0)
for _ in range(3000):
    gold = set(_rs.choice(30, size=_rs.integers(0, 8), replace=False).tolist())
    pred = set(_rs.choice(30, size=_rs.integers(0, 8), replace=False).tolist())
    a = f05_pair(pred, gold)
    b = f05_closed(len(pred & gold), len(pred), len(gold))
    assert abs(a - b) < 1e-9, (pred, gold, a, b)

ex = f05_pair({"S2-00047","S2-00193","S3-00812"}, {"S2-00047","S3-00812"})
print("worked example from the brief:", round(ex, 3), "(expected 0.714)")
assert abs(ex - 0.7142857) < 1e-6

def macro_f05(pred_map: dict, gold_map: dict) -> float:
    # Macro-average across every S1 entity in gold_map.
    tot = 0.0
    for s1, gold in gold_map.items():
        tot += f05_pair(pred_map.get(s1, set()), gold)
    return tot / max(1, len(gold_map))

print("metric OK")


# ============================================================================
# 3. Loading
# ============================================================================
def read_src(path: str, nrows=None) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False,
                     na_values=[], quoting=3, nrows=nrows,
                     on_bad_lines="warn")
    for c in ["business_name", "business_address", "country"]:
        if c not in df.columns: df[c] = ""
        df[c] = df[c].fillna("")
    return df

def read_gt(path: str, nrows=None) -> dict:
    gt = {}
    with open(path, encoding="utf-8") as f:
        header = f.readline()
        for i, line in enumerate(f):
            if nrows and i >= nrows: break
            parts = line.rstrip("\n").split("\t")
            s1 = parts[0]
            ids = parts[1] if len(parts) > 1 else ""
            gt[s1] = set(x for x in ids.split(",") if x)
    return gt

t0 = time.time()
NR = 200_000 if CFG["SMOKE"] else None
tr1 = read_src(f"{TRAIN}/train_source1.tsv", nrows=NR)
tr2 = read_src(f"{TRAIN}/train_source2.tsv", nrows=NR)
tr3 = read_src(f"{TRAIN}/train_source3.tsv", nrows=NR)
gt  = read_gt (f"{TRAIN}/train_ground_truth.tsv", nrows=NR)
print(f"train  S1={len(tr1):,}  S2={len(tr2):,}  S3={len(tr3):,}  gt={len(gt):,}   {time.time()-t0:.0f}s")
print(tr1.head(3).to_string())


# Sanity-check the two structural claims this pipeline is built on.
_all = [x for v in gt.values() for x in v]
print(f"GT entries {len(_all):,} | distinct {len(set(_all)):,} "
      f"-> each S2/S3 belongs to {'AT MOST ONE' if len(_all)==len(set(_all)) else 'MULTIPLE'} S1")

_c1 = dict(zip(tr1.entity_id, tr1.country))
_c23 = dict(zip(tr2.entity_id, tr2.country)); _c23.update(dict(zip(tr3.entity_id, tr3.country)))
_same = _diff = 0
for s1, ms in list(gt.items())[:200_000]:
    a = _c1.get(s1)
    for m in ms:
        b = _c23.get(m)
        if b is None: continue
        _same += (a == b); _diff += (a != b)
print(f"country: same={_same:,}  cross={_diff:,}  -> country is {'a HARD filter' if _diff==0 else 'NOT reliable'}")
del _all, _c1, _c23; gc.collect()


# ============================================================================
# 4. Normalisation and transliteration
# ============================================================================
# ---------- Indic -> Latin transliteration (static table, no external data) ----------
_DEV = {
 'अ':'a','आ':'aa','इ':'i','ई':'ii','उ':'u','ऊ':'uu','ऋ':'ri','ए':'e','ऐ':'ai','ओ':'o','औ':'au',
 'क':'k','ख':'kh','ग':'g','घ':'gh','ङ':'n','च':'ch','छ':'chh','ज':'j','झ':'jh','ञ':'n',
 'ट':'t','ठ':'th','ड':'d','ढ':'dh','ण':'n','त':'t','थ':'th','द':'d','ध':'dh','न':'n',
 'प':'p','फ':'ph','ब':'b','भ':'bh','म':'m','य':'y','र':'r','ल':'l','व':'v','श':'sh',
 'ष':'sh','स':'s','ह':'h','ळ':'l','क्ष':'ksh','त्र':'tr','ज्ञ':'gy',
 'ा':'a','ि':'i','ी':'i','ु':'u','ू':'u','ृ':'ri','े':'e','ै':'ai','ो':'o','ौ':'au',
 'ं':'n','ँ':'n','ः':'h','्':'','़':'','ॉ':'o','ॅ':'a','ऑ':'o',
 '०':'0','१':'1','२':'2','३':'3','४':'4','५':'5','६':'6','७':'7','८':'8','९':'9',
}
_BEN = {
 'অ':'a','আ':'aa','ই':'i','ঈ':'i','উ':'u','ঊ':'u','এ':'e','ঐ':'ai','ও':'o','ঔ':'au',
 'ক':'k','খ':'kh','গ':'g','ঘ':'gh','ঙ':'n','চ':'ch','ছ':'chh','জ':'j','ঝ':'jh','ঞ':'n',
 'ট':'t','ঠ':'th','ড':'d','ঢ':'dh','ণ':'n','ত':'t','থ':'th','দ':'d','ধ':'dh','ন':'n',
 'প':'p','ফ':'ph','ব':'b','ভ':'bh','ম':'m','য':'y','র':'r','ল':'l','শ':'sh','ষ':'sh',
 'স':'s','হ':'h','ড়':'r','ঢ়':'rh','য়':'y','ৎ':'t',
 'া':'a','ি':'i','ী':'i','ু':'u','ূ':'u','ে':'e','ৈ':'ai','ো':'o','ৌ':'au','্':'','ং':'n','ঃ':'h',
 '০':'0','১':'1','২':'2','৩':'3','৪':'4','৫':'5','৬':'6','৭':'7','৮':'8','৯':'9',
}
_TRANS = {}; _TRANS.update(_DEV); _TRANS.update(_BEN)
_INDIC_RE = re.compile(r'[ऀ-ॿঀ-৿]')

def translit(s: str) -> str:
    # Only pay the cost when an Indic codepoint is actually present.
    if not s or not _INDIC_RE.search(s): return s
    return "".join(_TRANS.get(ch, ch) for ch in s)

print("transliteration sample:")
for s in ["आदित्य लॉजिस्टिक्स प्रा. लि.", "राम मार्केटिंग प्राइवेट लिमिटेड", "পশ্চিমবঙ্গ", "मॉडर्न फाइनेंस"]:
    print(f"  {s}  ->  {translit(s)}")


# ---------- token / string normalisation ----------
LEGAL_SUF = set((
 "inc incorporated incorporation llc lc ltd ltda limited pvt pvtltd private corp corporation "
 "company co llp lp plc pte pty sarl sas sa sasu eurl sarlu gmbh ag bv nv oy ab as aps kg ohg kgaa "
 "srl spa snc scs sca gie associates assoc group holdings holding enterprises enterprise ventures "
 "industries industry international intl trading traders services service solutions solution "
 "systems system technologies technology sons bros brothers and the of"
).split())

ADDR_ABBR = {
 'road':'rd','street':'st','avenue':'ave','boulevard':'blvd','lane':'ln','drive':'dr','court':'ct',
 'place':'pl','square':'sq','highway':'hwy','parkway':'pkwy','circle':'cir','terrace':'ter',
 'apartment':'apt','building':'bldg','floor':'fl','suite':'ste','block':'blk','sector':'sec',
 'number':'no','opposite':'opp','near':'nr','north':'n','south':'s','east':'e','west':'w',
 'saint':'st','fort':'ft','mount':'mt','junction':'jn','phase':'ph','plot':'plt','ward':'wd',
 'nagar':'ngr','marg':'mg','post':'po','village':'vlg','district':'dist','taluka':'tq','tehsil':'tq',
}
ADDR_STOP = set("the of and a an at in on near behind opposite beside no number".split())

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE    = re.compile(r"\s+")

def base_norm(s: str) -> str:
    s = translit(s or "")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = s.replace("&", " and ")
    s = _PUNCT_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()

_DOMAIN_RE = re.compile(r"\b([a-z0-9\-]+)\.(com|net|org|in|co|io|biz|info|us|fr)\b")

def norm_name(s: str) -> str:
    s = (s or "").lower()
    s = _DOMAIN_RE.sub(r" \1 ", s)          # jitlabs.com -> jitlabs
    s = re.sub(r"\b(aka|dba|d/b/a|formerly|trading as)\b", " ", s)
    return base_norm(s)

def name_core(s: str) -> list:
    # Name tokens with legal suffixes removed -- the identity-bearing part.
    return [t for t in norm_name(s).split() if t not in LEGAL_SUF]

def norm_addr(s: str) -> str:
    s = base_norm(s)
    return " ".join(ADDR_ABBR.get(t, t) for t in s.split())

def addr_tokens(s: str):
    toks = norm_addr(s).split()
    nums  = [t for t in toks if any(c.isdigit() for c in t)]
    words = [t for t in toks if not any(c.isdigit() for c in t) and t not in ADDR_STOP]
    return words, nums

# quick visual check on real-looking inputs
for a, b in [("Aditya Logistics Pvt Ltd", "आदित्य लॉजिस्टिक्स प्रा. लि."),
             ("Secure Printing Consultants Inc", "Secure Printing Consultants [Incorporated]"),
             ("Jit Labs Private Limited", "jitlabs.com")]:
    print(f"{name_core(a)!s:55} vs {name_core(b)}")


# ============================================================================
# 5. Blocking / candidate generation
# ============================================================================
from sklearn.feature_extraction.text import TfidfVectorizer
import scipy.sparse as sp

def make_doc(name: str, addr: str) -> str:
    # One text field per record, with namespaced tokens so name/address/ngram
    # spaces cannot accidentally collide.
    nc = name_core(name)
    aw, an = addr_tokens(addr)
    toks = []
    toks += ["n_" + t for t in nc]
    toks += ["w_" + t for t in aw]
    toks += ["d_" + t for t in an]
    joined = "".join(nc)
    toks += ["g_" + joined[i:i+3] for i in range(max(0, len(joined) - 2))]
    return " ".join(toks)

def build_docs(df: pd.DataFrame) -> list:
    return [make_doc(n, a) for n, a in zip(df.business_name.values, df.business_address.values)]

def topk_candidates(s1_df, tgt_df, topk=None, max_df=None, chunk=None, verbose=True):
    # Returns (rows, cols, vals) arrays of the top-k target indices per S1 row.
    topk   = topk   or CFG["TOPK"]
    max_df = max_df or CFG["MAX_DF"]
    chunk  = chunk  or CFG["CHUNK_S1"]

    t0 = time.time()
    tgt_docs = build_docs(tgt_df)
    vec = TfidfVectorizer(analyzer=str.split, max_df=max_df, min_df=1,
                          sublinear_tf=True, dtype=np.float32)
    X_t = vec.fit_transform(tgt_docs)
    if verbose: print(f"  target matrix {X_t.shape} nnz={X_t.nnz:,}  ({time.time()-t0:.0f}s)")
    del tgt_docs; gc.collect()

    s1_docs = build_docs(s1_df)
    X_s = vec.transform(s1_docs)
    del s1_docs; gc.collect()
    if verbose: print(f"  source matrix {X_s.shape} nnz={X_s.nnz:,}  ({time.time()-t0:.0f}s)")

    X_tT = X_t.T.tocsr()
    n1 = X_s.shape[0]
    R, C, V = [], [], []
    for start in range(0, n1, chunk):
        end = min(start + chunk, n1)
        S = (X_s[start:end] @ X_tT).tocsr()      # sparse x sparse -> sparse
        for i in range(S.shape[0]):
            lo, hi = S.indptr[i], S.indptr[i+1]
            if lo == hi: continue
            idx = S.indices[lo:hi]; val = S.data[lo:hi]
            if len(idx) > topk:
                sel = np.argpartition(-val, topk)[:topk]
                idx, val = idx[sel], val[sel]
            order = np.argsort(-val)
            idx, val = idx[order], val[order]
            R.append(np.full(len(idx), start + i, dtype=np.int32))
            C.append(idx.astype(np.int32)); V.append(val.astype(np.float32))
        del S
        if verbose and (start // chunk) % 10 == 0:
            print(f"    {end:,}/{n1:,}  {time.time()-t0:.0f}s", flush=True)
        gc.collect()
    if not R: return (np.array([],dtype=np.int32),)*3
    return np.concatenate(R), np.concatenate(C), np.concatenate(V)

print("blocking utilities ready")


# ============================================================================
# 6. Feature engineering
# ============================================================================
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

def _h(s: str) -> np.int64:
    # stable 63-bit hash (Python's is salted per-process)
    import hashlib
    return np.int64(int(hashlib.blake2b(s.encode("utf8"), digest_size=8).hexdigest(), 16) >> 1)

class RecordSpace:
    # Holds every precomputed representation for one side of one country.
    #
    # The vocabulary is fitted on the **S1 side** and reused for targets. That is
    # lossless for every feature we compute: overlap and cosine only ever count tokens
    # the two records SHARE, so a token absent from S1 can never contribute to any
    # S1-target score. It is also what makes target sharding possible, because every
    # shard then lives in the same fixed vector space.
    #
    # `cnt` (|B|, the denominator of Jaccard/containment) is counted from the raw
    # documents, NOT from the matrix — otherwise target tokens outside S1's vocabulary
    # would be silently dropped and every overlap ratio would come out inflated.
    SPACES = ("core", "gram", "aw", "an")

    def __init__(self, df, vocab=None, name="side", quiet=False):
        t0 = time.time()
        self.ids = df.entity_id.values
        docs = {k: [] for k in self.SPACES}
        cnt  = {k: [] for k in self.SPACES}
        sort_sig, first_num, acro, pre4, ntok, alen, nlen, core_txt = [], [], [], [], [], [], [], []

        for nm, ad in zip(df.business_name.values, df.business_address.values):
            c = name_core(nm)
            j = "".join(c)
            w, d = addr_tokens(ad)
            g = [j[i:i+3] for i in range(max(0, len(j) - 2))]
            docs["core"].append(" ".join(c)); cnt["core"].append(len(set(c)))
            docs["gram"].append(" ".join(g)); cnt["gram"].append(len(set(g)))
            docs["aw"].append(" ".join(w));   cnt["aw"].append(len(set(w)))
            docs["an"].append(" ".join(d));   cnt["an"].append(len(set(d)))
            core_txt.append(" ".join(c))
            sort_sig.append(_h("|".join(sorted(c))) if c else np.int64(-1))
            first_num.append(_h(d[0]) if d else np.int64(-2))
            acro.append(_h("".join(t[0] for t in c)) if c else np.int64(-3))
            pre4.append(_h(j[:4]) if len(j) >= 4 else np.int64(-4))
            ntok.append(len(c)); nlen.append(len(j)); alen.append(len(ad or ""))

        self.sort_sig  = np.array(sort_sig,  dtype=np.int64)
        self.first_num = np.array(first_num, dtype=np.int64)
        self.acro      = np.array(acro,      dtype=np.int64)
        self.pre4      = np.array(pre4,      dtype=np.int64)
        self.ntok = np.array(ntok, dtype=np.float32)
        self.nlen = np.array(nlen, dtype=np.float32)
        self.alen = np.array(alen, dtype=np.float32)
        self.is_s3 = np.array([str(i)[:3] == "S3-" for i in self.ids], dtype=np.float32)
        self.core_txt = core_txt
        self.cnt = {k: np.asarray(v, dtype=np.float32) for k, v in cnt.items()}

        # ---- fit the vocabulary once (S1 side), or reuse the supplied one ----
        if vocab is None:
            vocab = {}
            for k in self.SPACES:
                tv = TfidfVectorizer(analyzer=str.split, binary=True, sublinear_tf=True,
                                     min_df=1, dtype=np.float32)
                tv.fit(docs[k]); vocab[k] = tv
        self.vocab = vocab

        # The binary indicator shares indices/indptr with the TF-IDF matrix instead of
        # being a second full copy: same sparsity pattern, only `data` differs.
        self.bin, self.tfidf = {}, {}
        for k in self.SPACES:
            M = vocab[k].transform(docs[k]).tocsr()
            self.tfidf[k] = M
            self.bin[k] = sp.csr_matrix((np.ones(M.data.shape[0], np.float32),
                                         M.indices, M.indptr), shape=M.shape)
            docs[k] = None
        del docs; gc.collect()
        if not quiet:
            print(f"  RecordSpace[{name}] {len(self.ids):,} rows  {time.time()-t0:.0f}s")

def rowwise_dot(A, rows, B, cols, batch=2_000_000):
    # elementwise product of A[rows] and B[cols], summed per row -- in batches
    out = np.empty(len(rows), dtype=np.float32)
    for s in range(0, len(rows), batch):
        e = min(s + batch, len(rows))
        out[s:e] = np.asarray(A[rows[s:e]].multiply(B[cols[s:e]]).sum(axis=1),
                              dtype=np.float32).ravel()
    return out

print("RecordSpace ready")


FEATURE_NAMES = []

def build_features(S: "RecordSpace", T: "RecordSpace", rows, cols, cos):
    # rows -> index into S, cols -> index into T, cos -> retrieval cosine
    global FEATURE_NAMES
    feats, names = [], []
    def add(v, n):
        feats.append(np.nan_to_num(v.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)); names.append(n)

    eps = 1e-6
    # ---- overlap features in each token space ----
    for k, tag in [("core", "name"), ("gram", "ng"), ("aw", "addrw"), ("an", "addrn")]:
        inter = rowwise_dot(S.bin[k], rows, T.bin[k], cols)
        a = S.cnt[k][rows]; b = T.cnt[k][cols]
        union = a + b - inter
        add(inter / (union + eps),            f"{tag}_jaccard")
        add(2 * inter / (a + b + eps),        f"{tag}_dice")
        add(inter / (np.minimum(a, b) + eps), f"{tag}_containment")
        add(inter,                            f"{tag}_inter")
        add(np.abs(a - b) / (np.maximum(a, b) + eps), f"{tag}_sizediff")
        # idf-weighted cosine: rare shared tokens are worth far more than common ones
        w = rowwise_dot(S.tfidf[k], rows, T.tfidf[k], cols)
        add(w, f"{tag}_tfidf_cos")

    # ---- exact signature agreements (array equality, effectively free) ----
    add((S.sort_sig[rows]  == T.sort_sig[cols]).astype(np.float32),  "sorted_name_eq")
    add((S.first_num[rows] == T.first_num[cols]).astype(np.float32), "first_addrnum_eq")
    add((S.acro[rows]      == T.acro[cols]).astype(np.float32),      "acronym_eq")
    add((S.pre4[rows]      == T.pre4[cols]).astype(np.float32),      "prefix4_eq")

    # ---- shape / presence ----
    add(S.ntok[rows], "s_ntok"); add(T.ntok[cols], "t_ntok")
    add(np.abs(S.nlen[rows] - T.nlen[cols]) / (np.maximum(S.nlen[rows], T.nlen[cols]) + eps), "namelen_ratio")
    add((T.alen[cols] == 0).astype(np.float32), "t_addr_missing")
    add((S.alen[rows] == 0).astype(np.float32), "s_addr_missing")
    add(T.is_s3[cols], "target_is_s3")
    add(cos, "retrieval_cos")

    # ---- rank features: position of this candidate inside its S1's list ----
    order = np.lexsort((-cos, rows))
    r_sorted = rows[order]; c_sorted = cos[order]
    start = np.r_[True, r_sorted[1:] != r_sorted[:-1]]
    grp_start = np.flatnonzero(start)
    grp_id = np.cumsum(start) - 1
    rank = np.arange(len(r_sorted)) - grp_start[grp_id]
    top1 = c_sorted[grp_start][grp_id]
    grp_end = np.r_[grp_start[1:], len(r_sorted)]
    # Broadcast group-level quantities to per-pair length BEFORE combining them.
    # (grp_end - grp_start) is one value per group; c_sorted[...][grp_id] is one per pair.
    gsize    = (grp_end - grp_start)[grp_id].astype(np.float32)          # per pair
    second_v = c_sorted[np.minimum(grp_start + 1, len(c_sorted) - 1)][grp_id]
    second   = np.where(gsize > 1, second_v, 0.0).astype(np.float32)     # per pair
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    add(rank[inv].astype(np.float32),                       "cand_rank")
    add((c_sorted / (top1 + eps))[inv],                     "cos_over_top1")
    add((top1 - c_sorted)[inv],                             "cos_gap_to_top1")
    add(gsize[inv],                                         "n_cands_for_s1")
    add((top1 - second)[inv],                               "top1_minus_top2")

    # ---- reverse rank: how does this S1 rank among the candidate's own suitors? ----
    order2 = np.lexsort((-cos, cols))
    c2 = cols[order2]; v2 = cos[order2]
    st2 = np.r_[True, c2[1:] != c2[:-1]]
    gs2 = np.flatnonzero(st2); gid2 = np.cumsum(st2) - 1
    rrank = np.arange(len(c2)) - gs2[gid2]
    rtop1 = v2[gs2][gid2]
    ge2 = np.r_[gs2[1:], len(c2)]
    inv2 = np.empty_like(order2); inv2[order2] = np.arange(len(order2))
    add(rrank[inv2].astype(np.float32),        "rev_rank")
    add((v2 / (rtop1 + eps))[inv2],            "rev_cos_over_top1")
    add(((ge2 - gs2)[gid2])[inv2].astype(np.float32), "n_suitors_for_target")
    # mutual best = this pair is simultaneously each other's #1
    add(((rank[inv] == 0) & (rrank[inv2] == 0)).astype(np.float32), "mutual_best")

    FEATURE_NAMES = names
    return np.vstack(feats).T.astype(np.float32)

print("feature builder ready")


# ============================================================================
# Optional: edit-distance features
# ============================================================================
try:
    from rapidfuzz.distance import JaroWinkler, Levenshtein
    from rapidfuzz import fuzz
    HAVE_RF = True
except Exception:
    HAVE_RF = False
print("rapidfuzz available:", HAVE_RF)

def fuzz_features(S, T, rows, cols, batch=1_000_000):
    if not HAVE_RF:
        return np.zeros((len(rows), 0), np.float32), []
    sa = S.core_txt; ta = T.core_txt
    jw = np.empty(len(rows), np.float32)
    ts = np.empty(len(rows), np.float32)
    pr = np.empty(len(rows), np.float32)
    for s in range(0, len(rows), batch):
        e = min(s + batch, len(rows))
        A = [sa[i] for i in rows[s:e]]; B = [ta[j] for j in cols[s:e]]
        jw[s:e] = [JaroWinkler.normalized_similarity(a, b) for a, b in zip(A, B)]
        ts[s:e] = [fuzz.token_sort_ratio(a, b) / 100.0 for a, b in zip(A, B)]
        pr[s:e] = [fuzz.partial_ratio(a, b) / 100.0 for a, b in zip(A, B)]
    return np.vstack([jw, ts, pr]).T.astype(np.float32), ["jw_sim", "token_sort", "partial_ratio"]

print("fuzz features ready")


# ============================================================================
# 7. The decision layer
# ============================================================================
def select_expected_f05(rows, probs, recall_adj=0.97, max_keep=None):
    # Vectorised greedy expected-F0.5 selection. Returns a boolean accept mask.
    n = len(rows)
    if n == 0: return np.zeros(0, dtype=bool)
    order = np.lexsort((-probs, rows))
    rs, ps = rows[order], probs[order].astype(np.float64)

    start = np.r_[True, rs[1:] != rs[:-1]]
    gs  = np.flatnonzero(start)
    gid = np.cumsum(start) - 1
    ge  = np.r_[gs[1:], n]

    csum = np.cumsum(ps)
    base = np.r_[0.0, csum[gs[1:] - 1]]
    ck   = csum - base[gid]                   # running expected-correct within group
    kk   = np.arange(n) - gs[gid] + 1         # 1-based position within group

    total = ck[ge - 1][gid]                   # expected true matches for this entity
    ghat  = np.maximum(total / recall_adj, ck)
    score = 1.25 * ck / (0.25 * ghat + kk)
    if max_keep is not None:
        score = np.where(kk <= max_keep, score, -1.0)

    # score for keeping nothing = P(entity is a true singleton)
    logq   = np.log(np.clip(1.0 - ps, 1e-12, 1.0))
    score0 = np.exp(np.add.reduceat(logq, gs))

    gmax = np.maximum.reduceat(score, gs)
    best_k = np.zeros(len(gs), dtype=np.int64)
    is_max = score >= (gmax[gid] - 1e-15)
    first_max_pos = np.full(len(gs), -1, dtype=np.int64)
    idx_max = np.flatnonzero(is_max)
    g_of_max = gid[idx_max]
    firsts = np.r_[True, g_of_max[1:] != g_of_max[:-1]]
    first_max_pos[g_of_max[firsts]] = kk[idx_max[firsts]]
    best_k = np.where(gmax > score0, first_max_pos, 0)

    acc_sorted = kk <= best_k[gid]
    accepted = np.zeros(n, dtype=bool)
    accepted[order] = acc_sorted
    return accepted


def select_fixed(rows, probs, thr):
    return probs >= thr


def resolve_conflicts(cols, probs, accepted):
    # Each S2/S3 id may be claimed by at most one S1 -> keep the highest-probability claim.
    idx = np.flatnonzero(accepted)
    if idx.size == 0: return accepted
    o  = np.lexsort((-probs[idx], cols[idx]))
    ii = idx[o]; c = cols[ii]
    keep = np.r_[True, c[1:] != c[:-1]]
    out = np.zeros_like(accepted)
    out[ii[keep]] = True
    return out


# ---- unit-test the selector against a brute-force optimum on random lists ----
def _brute_best_k(ps, recall_adj=0.97):
    ps = np.sort(np.asarray(ps, float))[::-1]
    tot = ps.sum(); best, bk = float(np.prod(1 - ps)), 0
    c = 0.0
    for k in range(1, len(ps) + 1):
        c += ps[k-1]
        g = max(tot / recall_adj, c)
        s = 1.25 * c / (0.25 * g + k)
        if s > best: best, bk = s, k
    return bk

_r = np.random.default_rng(1)
for _ in range(400):
    m = _r.integers(1, 12)
    ps = _r.random(m)
    rows_ = np.zeros(m, dtype=np.int64)
    acc = select_expected_f05(rows_, ps.astype(np.float32))
    assert acc.sum() == _brute_best_k(ps), (ps, acc.sum(), _brute_best_k(ps))
print("expected-F0.5 selector matches brute force on 400 random lists")


# ============================================================================
# 8. Per-country pipeline
# ============================================================================
def normalize_rows(X):
    from sklearn.preprocessing import normalize
    return normalize(X, norm="l2", axis=1, copy=False)

def _stack(space):
    return sp.hstack([space.tfidf[k] for k in RecordSpace.SPACES]).tocsr()

def retrieve_sharded(S, tgt_df, topk=None, chunk=None, shard=None, seed=42, verbose=True):
    # Returns (rows, cols, cos) with cols indexing into tgt_df.
    topk  = topk  or CFG["TOPK"]
    chunk = chunk or CFG["CHUNK_S1"]
    shard = shard or CFG["TARGET_SHARD"]
    n1, n2 = len(S.ids), len(tgt_df)
    t0 = time.time()
    if n1 == 0 or n2 == 0:
        return (np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros(0, np.float32))

    # Shuffle once so each shard is a random sample of the target side. That matters:
    # the document-frequency cap is estimated from the first shard, and a contiguous
    # slice of "all of S2 then all of S3" would give a biased estimate.
    perm   = np.random.default_rng(seed).permutation(n2).astype(np.int64)
    bounds = list(range(0, n2, shard)) + [n2]
    nsh    = len(bounds) - 1

    Xs_full = _stack(S)
    best_v  = np.zeros((n1, topk), np.float32)
    best_c  = np.full((n1, topk), -1, np.int64)
    keep = Xs = None

    for si in range(nsh):
        a, b = bounds[si], bounds[si + 1]
        sl   = perm[a:b]
        Tsh  = RecordSpace(tgt_df.iloc[sl], vocab=S.vocab, name=f"shard", quiet=True)
        Xt   = _stack(Tsh)
        del Tsh
        if keep is None:
            # Document-frequency cap, extrapolated from this shard to the whole target side.
            df_sh  = np.asarray((Xt > 0).sum(axis=0)).ravel().astype(np.float64)
            df_est = df_sh * (n2 / max(1, b - a))
            keep   = np.flatnonzero(df_est <= CFG["MAX_DF"])
            Xs     = normalize_rows(Xs_full[:, keep].tocsr())
            del Xs_full; gc.collect()
            if verbose:
                print(f"    vocab {len(df_sh):,} -> {len(keep):,} cols kept "
                      f"(MAX_DF={CFG['MAX_DF']}), {nsh} target shard(s)")
        Xt  = normalize_rows(Xt[:, keep].tocsr())
        XtT = Xt.T.tocsr()
        del Xt; gc.collect()

        for s in range(0, n1, chunk):
            e = min(s + chunk, n1)
            M = (Xs[s:e] @ XtT).tocsr()
            m = e - s
            nv = np.zeros((m, topk), np.float32)
            nc = np.full((m, topk), -1, np.int64)
            for i in range(m):
                lo, hi = M.indptr[i], M.indptr[i + 1]
                if lo == hi: continue
                idx = M.indices[lo:hi]; val = M.data[lo:hi]
                if len(idx) > topk:
                    sel = np.argpartition(-val, topk - 1)[:topk]
                    idx, val = idx[sel], val[sel]
                nv[i, :len(val)] = val
                nc[i, :len(idx)] = sl[idx]
            if nsh == 1:
                best_v[s:e] = nv; best_c[s:e] = nc
            else:
                cv = np.hstack([best_v[s:e], nv]); cc = np.hstack([best_c[s:e], nc])
                cv = np.where(cc >= 0, cv, -1.0)          # empty slots always sort last
                o  = np.argsort(-cv, axis=1, kind="stable")[:, :topk]
                rr = np.arange(m)[:, None]
                best_v[s:e] = np.maximum(cv[rr, o], 0.0); best_c[s:e] = cc[rr, o]
            del M, nv, nc
        del XtT; gc.collect()
        if verbose:
            print(f"    shard {si+1}/{nsh}: targets {a:,}-{b:,}   {time.time()-t0:.0f}s", flush=True)

    mask = best_c >= 0
    per  = mask.sum(axis=1)
    rows = np.repeat(np.arange(n1, dtype=np.int64), per)
    cols = best_c[mask].astype(np.int64)
    cos  = best_v[mask].astype(np.float32)
    del best_v, best_c, mask, Xs; gc.collect()
    if verbose:
        print(f"    {len(rows):,} candidate pairs  ({len(rows)/max(1,n1):.1f}/entity)  "
              f"{time.time()-t0:.0f}s")
    return rows, cols, cos


def process_country(s1_df, tgt_df, label=""):
    # S1-side vocabulary -> sharded retrieval -> compact target space over survivors only.
    print(f"[{label}] S1={len(s1_df):,}  targets={len(tgt_df):,}")
    S = RecordSpace(s1_df, vocab=None, name=f"{label}/S")
    rows, cols, cos = retrieve_sharded(S, tgt_df, seed=CFG["SEED"])
    if len(cols) == 0:
        return S, RecordSpace(tgt_df.iloc[:0], vocab=S.vocab, name=f"{label}/T", quiet=True), \
               rows, cols.astype(np.int64), cos
    used = np.unique(cols)
    T = RecordSpace(tgt_df.iloc[used], vocab=S.vocab, name=f"{label}/T")
    cols = np.searchsorted(used, cols).astype(np.int64)
    print(f"[{label}] compact target space: {len(used):,} of {len(tgt_df):,} records "
          f"({100*len(used)/max(1,len(tgt_df)):.1f}% reached)")
    del used; gc.collect()
    return S, T, rows, cols, cos

print("country pipeline ready")


# ============================================================================
# 9. Building the training set
# ============================================================================
def split_entities(ids, frac_valid=0.2, seed=42):
    h = np.array([int(_h(str(i)) % 1000) for i in ids])
    thr = int(frac_valid * 1000)
    return h >= thr, h < thr      # (train_mask, valid_mask)

def label_pairs(rows, cols, S, T, gold_map):
    # 1 when (S1, target) appears in ground truth.
    y = np.zeros(len(rows), dtype=np.int8)
    sid = S.ids; tid = T.ids
    for i in range(len(rows)):
        g = gold_map.get(sid[rows[i]])
        if g and tid[cols[i]] in g: y[i] = 1
    return y

def label_pairs_fast(rows, cols, S, T, gold_map):
    # Same thing, but hashing each gold pair once instead of a dict lookup per pair.
    gold_pairs = set()
    sid_set = set(S.ids.tolist())
    for s1, ms in gold_map.items():
        if s1 in sid_set:
            for m in ms: gold_pairs.add((s1, m))
    sid = S.ids; tid = T.ids
    y = np.fromiter(((sid[r], tid[c]) in gold_pairs for r, c in zip(rows, cols)),
                    dtype=np.int8, count=len(rows))
    return y

def blocking_recall(rows, cols, S, T, gold_map, pool_ids):
    # Ceiling on recall imposed by candidate generation.
    #
    # `pool_ids` must be the ids of the FULL target pool, not T.ids. T is the compact
    # space over targets that survived retrieval, so scoring against it would silently
    # drop every gold pair blocking missed -- i.e. it would report ~1.0 by construction.
    tid_ok = pool_ids if isinstance(pool_ids, set) else set(map(str, pool_ids))
    got = collections.defaultdict(set)
    sid = S.ids; tid = T.ids
    for r, c in zip(rows, cols): got[sid[r]].add(tid[c])
    tot = hit = 0
    for s1 in S.ids:
        g = {m for m in gold_map.get(s1, set()) if m in tid_ok}
        tot += len(g); hit += len(g & got.get(s1, set()))
    return (hit / tot if tot else float("nan")), tot

print("training helpers ready")


# ---------------- assemble train + valid across the training countries ----------------
def assemble(country, s1_all, t2_all, t3_all, gold_map, n_s1, max_targets=None, seed=42):
    s1c = s1_all[s1_all.country == country]
    t2c = t2_all[t2_all.country == country]
    t3c = t3_all[t3_all.country == country]

    r = np.random.default_rng(seed)
    if n_s1 and len(s1c) > n_s1:
        s1c = s1c.iloc[np.sort(r.choice(len(s1c), n_s1, replace=False))]

    tgt = pd.concat([t2c, t3c], ignore_index=True)
    if max_targets and len(tgt) > max_targets:
        # keep every true match of the sampled S1 entities, then fill with random distractors
        keep_ids = set()
        for s1 in s1c.entity_id.values: keep_ids |= gold_map.get(s1, set())
        is_keep = tgt.entity_id.isin(keep_ids).values
        pool = np.flatnonzero(~is_keep)
        n_extra = max(0, max_targets - int(is_keep.sum()))
        extra = r.choice(pool, min(n_extra, len(pool)), replace=False)
        sel = np.sort(np.concatenate([np.flatnonzero(is_keep), extra]))
        tgt = tgt.iloc[sel].reset_index(drop=True)

    pool_ids = set(tgt.entity_id.tolist())          # full pool, for an honest recall number
    S, T, rows, cols, cos = process_country(s1c, tgt, label=country)
    del tgt; gc.collect()
    rec, ntot = blocking_recall(rows, cols, S, T, gold_map, pool_ids)
    print(f"[{country}] blocking recall = {rec:.4f} over {ntot:,} reachable gold pairs")
    del pool_ids; gc.collect()

    X = build_features(S, T, rows, cols, cos)
    Xf, fn = fuzz_features(S, T, rows, cols)
    if Xf.shape[1]:
        X = np.hstack([X, Xf]); names = FEATURE_NAMES + fn
    else:
        names = list(FEATURE_NAMES)
    y = label_pairs_fast(rows, cols, S, T, gold_map)
    print(f"[{country}] pairs={len(y):,}  positives={y.sum():,} ({100*y.mean():.2f}%)  feats={X.shape[1]}")
    ram(f"pack {country}")
    # The sparse matrices were only needed to build X; drop them so N countries of packs
    # do not each keep a multi-GB RecordSpace alive. ids stay -- the labels need them.
    for sp_ in (S, T):
        sp_.bin = sp_.tfidf = sp_.vocab = None
        sp_.core_txt = None
    gc.collect()
    return dict(country=country, S=S, T=T, rows=rows, cols=cols, cos=cos,
                X=X, y=y, names=names, recall=rec)

TRAIN_COUNTRIES = sorted(tr1.country.unique().tolist())
print("training countries:", TRAIN_COUNTRIES)

packs = []
for c in TRAIN_COUNTRIES:
    packs.append(assemble(c, tr1, tr2, tr3, gt,
                          n_s1=CFG["N_TRAIN_S1"] + CFG["N_VALID_S1"],
                          max_targets=CFG["MAX_TARGETS"], seed=CFG["SEED"]))
    gc.collect()
ram("all packs built")


# ============================================================================
# 10. Model
# ============================================================================
import lightgbm as lgb

Xs_, ys_, gs_, cs_ = [], [], [], []
for p in packs:
    Xs_.append(p["X"]); ys_.append(p["y"])
    gs_.append(p["S"].ids[p["rows"]])
    cs_.append(np.full(len(p["y"]), p["country"]))
X_all = np.vstack(Xs_); y_all = np.concatenate(ys_)
g_all = np.concatenate(gs_); c_all = np.concatenate(cs_)
FEATS = packs[0]["names"]
del Xs_, ys_, gs_, cs_; gc.collect()
print("pairs", X_all.shape, "pos rate %.3f" % y_all.mean())

uniq = np.unique(g_all)
tr_mask_u, va_mask_u = split_entities(uniq, frac_valid=0.25, seed=CFG["SEED"])
tr_ent = set(uniq[tr_mask_u].tolist()); va_ent = set(uniq[va_mask_u].tolist())
in_tr = np.fromiter((e in tr_ent for e in g_all), dtype=bool, count=len(g_all))
in_va = ~in_tr
print(f"train pairs {in_tr.sum():,} / valid pairs {in_va.sum():,}   "
      f"entities {len(tr_ent):,} / {len(va_ent):,}")

params = dict(objective="binary", metric=["binary_logloss", "auc"],
              learning_rate=0.05, num_leaves=127, min_data_in_leaf=100,
              feature_fraction=0.85, bagging_fraction=0.85, bagging_freq=1,
              lambda_l2=1.0, num_threads=os.cpu_count(), verbose=-1, seed=CFG["SEED"])

dtr = lgb.Dataset(X_all[in_tr], label=y_all[in_tr], feature_name=FEATS)
dva = lgb.Dataset(X_all[in_va], label=y_all[in_va], feature_name=FEATS, reference=dtr)
model = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                  valid_names=["valid"],
                  callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])
print("best iter:", model.best_iteration)

imp = pd.DataFrame({"feature": FEATS,
                    "gain": model.feature_importance("gain")}).sort_values("gain", ascending=False)
print(imp.head(25).to_string(index=False))


# ---- calibration check: predicted probability vs observed frequency ----
pv = model.predict(X_all[in_va], num_iteration=model.best_iteration)
bins = np.linspace(0, 1, 11)
bi = np.clip(np.digitize(pv, bins) - 1, 0, 9)
print(f"{'bin':>12} {'n':>10} {'pred':>8} {'actual':>8}")
for b in range(10):
    m = bi == b
    if m.sum() == 0: continue
    print(f"{bins[b]:.1f}-{bins[b+1]:.1f} {m.sum():10,} {pv[m].mean():8.3f} {y_all[in_va][m].mean():8.3f}")

from sklearn.isotonic import IsotonicRegression
_half = np.zeros(in_va.sum(), dtype=bool); _half[::2] = True
iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
iso.fit(pv[_half], y_all[in_va][_half])
print("\nisotonic calibrator fitted on half the validation pairs")


# ============================================================================
# 11. Decision bake-off on held-out entities
# ============================================================================
def predictions_to_map(s1_ids_all, rows, cols, S, T, accept):
    out = {s: set() for s in s1_ids_all}
    sid = S.ids; tid = T.ids
    ai = np.flatnonzero(accept)
    for i in ai: out[sid[rows[i]]].add(tid[cols[i]])
    return out

def score_decision(rows, cols, cos, probs, S, T, gold_map, s1_universe,
                   mode="adaptive", thr=0.5, resolve=True, recall_adj=0.97):
    if mode == "adaptive":
        acc = select_expected_f05(rows.astype(np.int64), probs.astype(np.float32),
                                  recall_adj=recall_adj)
    else:
        acc = probs >= thr
    if resolve:
        acc = resolve_conflicts(cols, probs.astype(np.float32), acc)
    pred = predictions_to_map(s1_universe, rows, cols, S, T, acc)
    gold = {s: gold_map.get(s, set()) for s in s1_universe}
    return macro_f05(pred, gold), acc

# assemble validation arrays per country pack
va_results = []
for p in packs:
    sid = p["S"].ids
    m = np.fromiter((s in va_ent for s in sid[p["rows"]]), dtype=bool, count=len(p["rows"]))
    if m.sum() == 0: continue
    pr = model.predict(p["X"][m], num_iteration=model.best_iteration)
    va_results.append(dict(country=p["country"], S=p["S"], T=p["T"],
                           rows=p["rows"][m], cols=p["cols"][m], cos=p["cos"][m],
                           probs=pr,
                           universe=[s for s in sid if s in va_ent]))
    print(f"[{p['country']}] validation pairs {m.sum():,} over {len(va_results[-1]['universe']):,} entities")

# ---- split the held-out entities into a TUNE half and a SCORE half ----
TUNE_ENT = {s for s in va_ent if _h(str(s)) % 2 == 0}
for v in va_results:
    sr = v["S"].ids[v["rows"]]
    v["m_tune"]    = np.fromiter((s in TUNE_ENT for s in sr), dtype=bool, count=len(sr))
    v["m_score"]   = ~v["m_tune"]
    v["uni_tune"]  = [s for s in v["universe"] if s in TUNE_ENT]
    v["uni_score"] = [s for s in v["universe"] if s not in TUNE_ENT]
print(f"\ntune entities {sum(len(v['uni_tune']) for v in va_results):,} / "
      f"score entities {sum(len(v['uni_score']) for v in va_results):,}")

def eval_all(mode, thr=0.5, resolve=True, use_iso=False, recall_adj=0.97, split="score"):
    mk, uk = ("m_tune", "uni_tune") if split == "tune" else ("m_score", "uni_score")
    tot, n = 0.0, 0
    for v in va_results:
        m = v[mk]
        if m.sum() == 0 or not v[uk]: continue
        pr = iso.predict(v["probs"][m]) if use_iso else v["probs"][m]
        s, _ = score_decision(v["rows"][m], v["cols"][m], v["cos"][m], pr, v["S"], v["T"],
                              gt, v[uk], mode=mode, thr=thr,
                              resolve=resolve, recall_adj=recall_adj)
        tot += s * len(v[uk]); n += len(v[uk])
    return tot / max(1, n)

# ---- 1. tune on the TUNE half ----
print("\n--- fixed-threshold sweep, tuned on the TUNE half ---")
best_thr, _bt = 0.5, -1
for thr in [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8]:
    s = eval_all("fixed", thr=thr, resolve=True, split="tune")
    flag = ""
    if s > _bt: _bt, best_thr, flag = s, thr, "  <-- best"
    print(f"  thr={thr:.2f}   macro F0.5 = {s:.4f}{flag}")

best_radj, _br = 0.97, -1
for radj in [1.0, 0.97, 0.90]:
    s = eval_all("adaptive", recall_adj=radj, resolve=True, split="tune")
    if s > _br: _br, best_radj = s, radj
print(f"  adaptive recall_adj tuned to {best_radj}")

# ---- 2. report everything on the untouched SCORE half ----
print("\n--- scored on the held-out SCORE half (nothing tuned on it) ---")
fx_raw  = eval_all("fixed", thr=best_thr, resolve=True)
fx_nore = eval_all("fixed", thr=best_thr, resolve=False)
ad_raw  = eval_all("adaptive", recall_adj=best_radj, resolve=True)
ad_iso  = eval_all("adaptive", recall_adj=best_radj, resolve=True, use_iso=True)
ad_nore = eval_all("adaptive", recall_adj=best_radj, resolve=False)
print(f"  fixed threshold ({best_thr}), resolved      = {fx_raw:.4f}")
print(f"  fixed threshold ({best_thr}), NOT resolved  = {fx_nore:.4f}")
print(f"  adaptive, resolved, raw probs        = {ad_raw:.4f}")
print(f"  adaptive, resolved, isotonic probs   = {ad_iso:.4f}")
print(f"  adaptive, NO conflict resolution     = {ad_nore:.4f}")

# ---- 3. choose, with a margin: don't adopt the more complex rule on noise ----
MARGIN = 0.001
USE_ISO   = ad_iso > ad_raw
ad_best   = max(ad_raw, ad_iso)
BEST_MODE = "adaptive" if ad_best > fx_raw + MARGIN else "fixed"
if BEST_MODE == "fixed": USE_ISO = False
print(f"\n==> chosen: mode={BEST_MODE}  thr={best_thr}  isotonic={USE_ISO}  "
      f"score={max(ad_best, fx_raw):.4f}")
print(f"    (adaptive - fixed = {ad_best - fx_raw:+.4f}; needs > +{MARGIN} to be adopted)")
print(f"    conflict resolution is worth {fx_raw - fx_nore:+.4f} on the fixed rule")


# ============================================================================
# Cross-country transfer — our France dry run
# ============================================================================
if len(packs) >= 2 and not CFG["SMOKE"]:
    for held in range(len(packs)):
        tr_idx = [i for i in range(len(packs)) if i != held]
        Xtr = np.vstack([packs[i]["X"] for i in tr_idx])
        ytr = np.concatenate([packs[i]["y"] for i in tr_idx])
        m = lgb.train(dict(params, verbose=-1),
                      lgb.Dataset(Xtr, label=ytr, feature_name=FEATS),
                      num_boost_round=min(600, model.best_iteration or 600))
        p = packs[held]
        pr = m.predict(p["X"])
        uni = list(dict.fromkeys(p["S"].ids.tolist()))
        s, _ = score_decision(p["rows"], p["cols"], p["cos"], pr, p["S"], p["T"],
                              gt, uni, mode=BEST_MODE, thr=best_thr,
                              recall_adj=best_radj, resolve=True)
        print(f"  train on {[packs[i]['country'] for i in tr_idx]} -> test on "
              f"{p['country']}: macro F0.5 = {s:.4f}")
        del Xtr, ytr, m; gc.collect()
else:
    print("skipped (need >=2 training countries and SMOKE=False)")


# ============================================================================
# 12. Test inference
# ============================================================================
# ---- checkpoint the model, or reload it after a disconnect ----
#
# If the kernel died during inference: re-run sections 0-8 (they only define things),
# then run THIS cell and continue from section 12. Sections 9-11 retrain and are skipped.
MODEL_CKPT = os.path.join(WORK, "model.txt")
DEC_CKPT   = os.path.join(WORK, "decision.pkl")

if "model" in globals():
    try:
        model.save_model(MODEL_CKPT, num_iteration=model.best_iteration)
    except Exception:
        MODEL_CKPT = os.path.join(WORK, "model.pkl")
        with open(MODEL_CKPT, "wb") as f: pickle.dump(model, f)
    with open(DEC_CKPT, "wb") as f:
        pickle.dump(dict(mode=BEST_MODE, thr=best_thr, radj=best_radj, use_iso=USE_ISO,
                         iso=iso, feats=FEATS, best_iter=model.best_iteration,
                         train_countries=TRAIN_COUNTRIES), f)
    BEST_ITER = model.best_iteration
    print("checkpointed ->", MODEL_CKPT)
else:
    import lightgbm as lgb
    if not os.path.exists(DEC_CKPT):
        raise RuntimeError(f"no checkpoint in {WORK} - run sections 9-11 to train first")
    with open(DEC_CKPT, "rb") as f: _d = pickle.load(f)
    model = (lgb.Booster(model_file=MODEL_CKPT) if os.path.exists(MODEL_CKPT)
             else pickle.load(open(os.path.join(WORK, "model.pkl"), "rb")))
    BEST_MODE, best_thr, best_radj = _d["mode"], _d["thr"], _d["radj"]
    USE_ISO, iso, FEATS = _d["use_iso"], _d["iso"], _d["feats"]
    BEST_ITER, TRAIN_COUNTRIES = _d["best_iter"], _d.get("train_countries", [])
    print(f"reloaded model from {WORK}: mode={BEST_MODE} thr={best_thr} "
          f"iso={USE_ISO} iter={BEST_ITER} feats={len(FEATS)}")

# ---- release everything training-only before inference starts ----
for _n in ["packs", "X_all", "y_all", "g_all", "c_all", "va_results",
           "dtr", "dva", "tr1", "tr2", "tr3", "gt", "pv", "imp", "uniq", "in_tr", "in_va"]:
    if _n in globals(): del globals()[_n]
gc.collect()
ram("training state released")


def read_country(path, country, chunksize=1_000_000):
    # Stream the file and keep only one country's rows, so we never hold all of test in RAM.
    parts = []
    for ch in pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_values=[],
                          quoting=3, nrows=NR, chunksize=chunksize, on_bad_lines="warn"):
        for c in ["business_name", "business_address", "country"]:
            if c not in ch.columns: ch[c] = ""
            ch[c] = ch[c].fillna("")
        sel = ch[ch.country == country]
        if len(sel): parts.append(sel)
    if not parts:
        return pd.DataFrame(columns=["entity_id", "business_name", "business_address", "country"])
    return pd.concat(parts, ignore_index=True)

def frag(kind, c):
    return os.path.join(WORK, f"{kind}_{re.sub(r'[^A-Za-z0-9]+', '_', str(c))}.tsv")

def emit_frag(path, n1, sid, tid, rows_sel, cols_sel):
    # One line per S1 entity in this country, including the empty ones. Grouped with
    # bincount/cumsum rather than a dict of sets: O(n) and no per-entity Python object.
    o = np.argsort(rows_sel, kind="stable")
    r = rows_sel[o]; c = cols_sel[o]
    cnt   = np.bincount(r, minlength=n1)
    ends  = np.cumsum(cnt); starts = ends - cnt
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        for i in range(n1):
            a, b = starts[i], ends[i]
            f.write(sid[i])
            f.write("\t")
            if b > a:
                f.write(",".join(sorted(set(tid[c[a:b]].tolist()))))
            f.write("\n")
    os.replace(tmp, path)          # atomic: a half-written fragment is never mistaken for done

TEST_COUNTS = pd.read_csv(f"{TEST}/test_source1.tsv", sep="\t", dtype=str, usecols=["country"],
                          keep_default_na=False, na_values=[], quoting=3,
                          nrows=NR).country.value_counts()
TEST_COUNTRIES = sorted(TEST_COUNTS.index.tolist())
N_TEST_S1 = int(TEST_COUNTS.sum())
print(TEST_COUNTS.to_string())
print(f"\n{len(TEST_COUNTRIES)} test countries, {N_TEST_S1:,} S1 entities total")
unseen = [c for c in TEST_COUNTRIES if c not in TRAIN_COUNTRIES]
print("countries with NO training data:", unseen or "none")


for country in TEST_COUNTRIES:
    t0 = time.time()
    fm, fc = frag("match", country), frag("cand", country)
    want = int(TEST_COUNTS[country])
    if CFG["RESUME"] and os.path.exists(fm) and os.path.exists(fc):
        got = sum(1 for _ in open(fm, encoding="utf-8"))
        if got == want:
            print(f"### {country}: resuming from checkpoint ({got:,} rows) - skipped")
            continue
        print(f"### {country}: checkpoint has {got:,} rows, expected {want:,} - recomputing")

    s1c = read_country(f"{TEST}/test_source1.tsv", country)
    tgt = pd.concat([read_country(f"{TEST}/test_source2.tsv", country),
                     read_country(f"{TEST}/test_source3.tsv", country)], ignore_index=True)
    print(f"\n### {country}: S1={len(s1c):,} targets={len(tgt):,}")
    ram(f"{country} loaded")

    S, T, rows, cols, cos = process_country(s1c, tgt, label=f"test/{country}")
    del tgt; gc.collect()
    ram(f"{country} retrieved")

    X = build_features(S, T, rows, cols, cos)
    Xf, fn = fuzz_features(S, T, rows, cols)
    if Xf.shape[1]: X = np.hstack([X, Xf])
    del Xf; gc.collect()
    if X.shape[1] != len(FEATS):
        raise RuntimeError(
            f"feature count changed: the model was trained on {len(FEATS)} columns but "
            f"inference built {X.shape[1]}. Most likely rapidfuzz was available for one "
            f"phase and not the other (HAVE_RF={HAVE_RF}); the columns would be misaligned.")
    probs = model.predict(X, num_iteration=BEST_ITER)
    del X; gc.collect()
    if USE_ISO: probs = iso.predict(probs)
    probs = np.asarray(probs, dtype=np.float32)

    if BEST_MODE == "adaptive":
        acc = select_expected_f05(rows.astype(np.int64), probs, recall_adj=best_radj)
    else:
        acc = probs >= best_thr
    if CFG["RESOLVE_CONFLICTS"]:
        acc = resolve_conflicts(cols, probs, acc)

    n1 = len(s1c); sid = S.ids; tid = T.ids
    assert n1 == want, f"{country}: streamed {n1:,} S1 rows but header count says {want:,}"
    emit_frag(fc, n1, sid, tid, rows, cols)
    ai = np.flatnonzero(acc)
    emit_frag(fm, n1, sid, tid, rows[ai], cols[ai])

    npred = int(np.bincount(rows[ai], minlength=n1).astype(bool).sum())
    print(f"  {country}: non-empty {npred:,}/{n1:,} ({100*npred/max(1,n1):.1f}%)  "
          f"avg list {len(ai)/max(1,n1):.2f}   {time.time()-t0:.0f}s  -> {os.path.basename(fm)}")
    del S, T, s1c, rows, cols, cos, probs, acc, ai; gc.collect()
    ram(f"{country} done")


# ============================================================================
# 13. Writing the submission files
# ============================================================================
def concat_frags(kind, header2, dest):
    with open(dest, "w", encoding="utf-8", newline="") as out:
        out.write(f"source1_entity_id\t{header2}\n")
        for c in TEST_COUNTRIES:
            p = frag(kind, c)
            if not os.path.exists(p):
                raise FileNotFoundError(f"missing fragment {p} - re-run the inference cell")
            with open(p, encoding="utf-8") as f:
                shutil.copyfileobj(f, out)
    return dest

MATCH_TSV = concat_frags("match", "matched_entity_ids", f"{OUT}/matching_results.tsv")
CAND_TSV  = concat_frags("cand",  "candidate_entity_ids", f"{OUT}/candidate_pairs.tsv")
for p in [MATCH_TSV, CAND_TSV]:
    n = sum(1 for _ in open(p, encoding="utf-8")) - 1
    print(f"{p}: {n:,} rows  ({os.path.getsize(p)/1e6:.1f} MB)")


# ---- self-checks mirroring the official validator, before spending a submission ----
issues, seen, nrow, npred, nids = [], set(), 0, 0, 0
with open(MATCH_TSV, encoding="utf-8") as fm, open(CAND_TSV, encoding="utf-8") as fc:
    next(fm); next(fc)
    for ln, (lm, lc) in enumerate(zip(fm, fc), 2):
        s1, _, rm = lm.rstrip("\n").partition("\t")
        s1c_, _, rc = lc.rstrip("\n").partition("\t")
        nrow += 1
        if s1 != s1c_:
            issues.append(f"line {ln}: match/candidate files disagree on entity ({s1} vs {s1c_})")
            if len(issues) > 20: break
            continue
        if s1 in seen: issues.append(f"line {ln}: duplicate source1_entity_id {s1}")
        seen.add(s1)
        ids = [x for x in rm.split(",") if x]
        if len(ids) != len(set(ids)): issues.append(f"line {ln}: duplicate id within list for {s1}")
        bad = [x for x in ids if not (x.startswith("S2-") or x.startswith("S3-"))]
        if bad: issues.append(f"line {ln}: ids that are not S2-/S3- {bad[:3]}")
        if not set(ids) <= set(x for x in rc.split(",") if x):
            issues.append(f"line {ln}: {s1} has matches that were never candidates")
        npred += bool(ids); nids += len(ids)
        if len(issues) > 20: break

if nrow != N_TEST_S1:
    issues.append(f"wrote {nrow:,} rows but the test set has {N_TEST_S1:,} S1 entities")
print(f"rows={nrow:,}  non-empty={npred:,} ({100*npred/max(1,nrow):.1f}%)  "
      f"avg list={nids/max(1,nrow):.2f}")
print("\n" + ("PASS - files look submittable" if not issues
      else "ISSUES:\n" + "\n".join(f"  {i}" for i in issues[:20])))
del seen; gc.collect()


# Official validator (run from the student_resource directory).
import subprocess, shlex
vs = os.path.join(DATA_DIR, "utils", "validate_submission.py")
if os.path.exists(vs):
    cmd = [sys.executable, vs, "--matching", f"{OUT}/matching_results.tsv",
           "--candidate", f"{OUT}/candidate_pairs.tsv", "--test-dir", TEST]
    print(" ".join(shlex.quote(c) for c in cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-4000:]); print(r.stderr[-2000:]); print("exit code:", r.returncode)
else:
    print("validator not found at", vs)
