# Colab Runbook — Amazon ML Challenge 2026, Business Entity Resolution

Everything below refers to `amazon_ml_2026_entity_resolution.ipynb`. The notebook has 45 cells in
14 numbered sections; section numbers in this document are the ones printed in the notebook's own
markdown headings.

The short version: upload the data zip to Drive once, open the notebook in Colab on a **High-RAM**
runtime, run it once with `SMOKE = True` to prove the plumbing (a couple of minutes), then flip
`SMOKE = False` and run it for real. Checkpoints are written as you go, so a disconnect costs you
one country, not the whole run.

---

## Step 1 — Put the data where Colab can find it

Upload **`6ab10eb3b23ba_student_resource.zip`** (1.09 GB) to the top level of your Google Drive.
Upload it once; it stays there across sessions and across runtime resets.

You do not need to unzip it. Section 0b mounts Drive, finds any file matching
`*student_resource*.zip`, and unzips it to `/content` — which is local SSD. That detail matters:
Drive is a network mount, and reading 2.5 GB of TSV straight off it is several times slower than
reading it from `/content`.

The search order in `find_data()` is: an already-unzipped tree under `/kaggle/input`, `/content`,
or the current directory first; then `student_resource` folders on Drive; then zips. So if you have
already unzipped it into `/content/student_resource`, that wins and nothing is re-extracted.

## Step 2 — Open the notebook and pick the runtime

Upload the `.ipynb` to Colab (File → Upload notebook), or put it in Drive and open it from there.

Then **Runtime → Change runtime type**:

- **High-RAM (~51 GB)** if you have Colab Pro. This is what you want. It selects the `highram`
  profile automatically: `N_TRAIN_S1=250,000`, `TOPK=40`, `MAX_TARGETS=1,200,000`.
- **Standard CPU (~13 GB)** on the free tier still completes, but it drops to the `lowram` profile
  (`N_TRAIN_S1=60,000`, `TOPK=30`), which costs real score. `TOPK` is one of the two knobs that
  actually move the number — see Step 7.

A GPU does nothing here. LightGBM runs on CPU in this configuration and the retrieval is sparse
linear algebra. Picking a GPU runtime only burns your quota.

Section 0 prints what it detected:

```
colab=True  kaggle=False  RAM=51.0 GB  cpus=8
```

and section 1 prints the profile it chose from that. If the profile looks wrong, set
`PROFILE = "highram"` explicitly in the section 1 cell.

## Step 3 — Smoke run first (do not skip this)

`CFG["SMOKE"]` is **`True` out of the box**. Leave it. Run **Runtime → Run all**.

The smoke run reads only the first 200,000 rows of each file and shrinks every size knob, so it
finishes in a couple of minutes and still exercises every line of the pipeline end to end. What you
are checking is that it reaches section 13 and prints:

```
rows=1,508  non-empty=1,137 (75.4%)  avg list=2.48
PASS - files look submittable
PASS — no blocking issues found. Safe to submit.
```

(Your row counts will differ — that line is from the miniature test harness. What matters is that
both `PASS` lines appear.)

The scores printed during a smoke run are meaningless. The point is that the output format, the
file plumbing, the validator, and the checkpoint/resume machinery all work *before* you spend hours.

If the smoke run fails, it will almost always be in section 0b with a `FileNotFoundError` — the zip
is not where the notebook looked. Fix that and re-run; nothing downstream depends on state from a
failed run.

## Step 4 — The real run

In the **section 1** cell change one line:

```python
    SMOKE         = False,  # <<< START HERE. Set False for the real run.
```

Then **Runtime → Restart and run all**. Restart matters: the smoke run left 200k-row dataframes and
a smoke-trained model in memory, and you do not want either of those bleeding into the real run.

Rough budget on a High-RAM Colab box. These are estimates extrapolated from the verified small-scale
runs, not measurements at full scale, so treat them as order-of-magnitude:

| Phase | Sections | Estimate |
|---|---|---|
| Load train + structural checks | 3 | 3–6 min |
| Build train packs (blocking + features + labels, per country) | 9 | 45–90 min |
| LightGBM training | 10 | 15–40 min |
| Calibration + decision bake-off | 11 | 5–15 min |
| Test inference (~1.7M S1 entities, all countries) | 12 | 2–5 hours |
| Write + validate submission | 13 | 2–5 min |

Total, call it **4 to 7 hours**. That is longer than Colab's idle timeout, which is why Step 5
exists.

Do not literally walk away at "Run all" the first time. Stop after section 11 and read three things:

1. **Blocking recall**, printed per country in section 9. The small-scale runs measured 0.9954
   (India) and 0.9998 (US) against the full target pool. If you see something in the 0.80s, `TOPK`
   or `MAX_DF` is wrong for the full-scale data and the ceiling on your score just dropped by that
   much — no amount of model tuning recovers it.
2. **The calibration table** in section 10. The `pred` and `actual` columns should track each other
   down the bins. Badly miscalibrated probabilities break the adaptive selector specifically.
3. **The bake-off result** in section 11. It scores the fixed threshold, the adaptive rule, and the
   adaptive rule with isotonic calibration on a held-out half, and sets `BEST_MODE` to whichever
   won. Four independent experiments so far have all picked `fixed`; if yours picks `adaptive`,
   that is new information, and it is worth checking that the margin is real and not noise.

Then run section 12 onward.

## Step 5 — When Colab disconnects (it will)

The pipeline is built to survive this. Two independent checkpoint layers:

**The model.** The first cell of section 12 saves `model.txt` and `decision.pkl` to `WORK/` — which
is on Drive when Drive is mounted, so it survives the VM being recycled entirely.

**Per-country inference fragments.** The section 12 loop writes `match_<country>.tsv` and
`cand_<country>.tsv` as each country finishes, and writes them atomically (to a `.part` file, then
renames), so a fragment is either complete or absent — never half-written.

### Recovery procedure

1. Reconnect. Colab gives you a fresh VM with an empty `/content`.
2. Run **sections 0 through 8**. These only define functions and load data; they retrain nothing.
   Make sure `SMOKE = False` is still set in section 1.
3. **Skip sections 9, 10 and 11** — those are the training sections.
4. Run the **first cell of section 12**. Because `model` is no longer in `globals()`, it takes the
   reload branch and prints:

   ```
   reloaded model from /content/drive/MyDrive/amazonml2026_work: mode=fixed thr=0.55 iso=False iter=40 feats=44
   ```

5. Run the rest of section 12 and all of section 13. Countries that already have complete fragments
   print `resuming from checkpoint (… rows) - skipped` and cost nothing.

This path is verified: a run that skipped the five training cells entirely, reloaded the checkpoint,
and re-ran inference produced **byte-identical** output files to the uninterrupted run, and both
passed the official validator.

The resume check compares the fragment's row count against the expected S1 count for that country
from the test file header scan. A fragment with the wrong number of rows is discarded and the
country recomputed, so a country interrupted mid-write is never silently accepted.

`CFG["RESUME"] = False` forces everything to recompute if you ever want a clean slate.

### Keeping the session alive

Colab disconnects an idle browser tab. Keep the tab visible, or keep the machine awake. There are
JavaScript keep-alive snippets floating around; they violate Colab's terms, so the honest advice is
to check in on it every half hour or run on Kaggle instead (30 GB, 12-hour sessions, no idle
disconnect — the notebook detects Kaggle and picks the `kaggle` profile automatically).

## Step 6 — Collect the submission

Section 13 writes both files to `./output/` and then runs two validators: a self-check that mirrors
the official rules line by line, and the competition's own `utils/validate_submission.py`. Both must
print `PASS`.

The self-check catches, specifically: wrong row count, duplicate `source1_entity_id`, duplicate IDs
inside one list, IDs that are not `S2-`/`S3-`, and matches that were never candidates (which would
make `candidate_pairs.tsv` inconsistent with `matching_results.tsv`).

Download both files from the Colab file browser, or add a cell to copy them to Drive:

```python
import shutil, os
dst = "/content/drive/MyDrive/amazonml2026_submission"
os.makedirs(dst, exist_ok=True)
for f in ["matching_results.tsv", "candidate_pairs.tsv"]:
    shutil.copy(f"{OUT}/{f}", dst)
print(os.listdir(dst))
```

Then assemble the zip locally, with this exact layout:

```
submission.zip
├── output/
│   ├── matching_results.tsv
│   └── candidate_pairs.tsv
├── code/
│   └── business_entity_resolution/
│       ├── src/
│       ├── README.md
│       └── requirements.txt
└── Documentation_template.md        (filled in)
```

`code/business_entity_resolution/` and the filled documentation are already prepared in this
workspace — see `code/business_entity_resolution/README.md`.

## Step 7 — If you have time left, tune these two things

The measured headroom is lopsided, and it is worth knowing where it is before you spend your
remaining hours. In the controlled experiment, the oracle ceiling *given the candidate set* was
0.9899 against 0.9491 actually achieved. That is **0.041 of headroom sitting in blocking**. The
total spread across every decision rule tested — adaptive, fixed, calibrated, uncalibrated — was
0.0026. The decision layer is essentially solved; candidate generation is not.

So, in priority order:

1. **`TOPK`** (currently 40 on `highram`). More candidates per entity means a higher recall ceiling
   and a longer inference run. Cost is roughly linear in both.
2. **`MAX_DF`** (currently 3000). Tokens appearing in more than this many targets are dropped from
   the vector space as uninformative. Too low and you throw away real signal in countries with
   repetitive naming; too high and retrieval slows down and fills the top-K with noise.

Both can be swept without editing the notebook. Every `CFG` key is overridable from the environment
with an `ER_` prefix, which is read twice — once before the smoke defaults are applied and once
after — so an explicit override always wins:

```python
import os
os.environ["ER_TOPK"] = "60"
os.environ["ER_MAX_DF"] = "5000"
# then re-run the section 1 cell
```

Run a sweep on a single country by temporarily setting `TRAIN_COUNTRIES = ["India"]` after the
section 9 cell defines it, and read the blocking recall line. That is a few minutes per setting
instead of an hour.

Things **not** worth your remaining time: the decision rule (measured four times, fixed threshold
wins every time), isotonic calibration (measured, loses), and hyperparameter tuning on LightGBM
(the features carry the signal; the trees are not the bottleneck).

---

## Reference

### Where things live at runtime

| Name | Colab path | Survives disconnect |
|---|---|---|
| `DATA_DIR` | `/content/student_resource` | no (re-unzipped from Drive) |
| `OUT` | `./output` | no — **download or copy to Drive** |
| `WORK` | `/content/drive/MyDrive/amazonml2026_work` | yes |

If Drive is not mounted, `WORK` falls back to `./work` and the section 0b output says
`(local only)` instead of `(checkpoints survive a disconnect)`. That is your warning that a
disconnect will cost you the entire run.

### Config knobs worth knowing

| Key | `lowram` | `kaggle` | `highram` | What it does |
|---|---|---|---|---|
| `N_TRAIN_S1` | 60,000 | 150,000 | 250,000 | S1 entities sampled per country for training |
| `N_VALID_S1` | 20,000 | 40,000 | 60,000 | additional S1 entities held out |
| `MAX_TARGETS` | 400,000 | 800,000 | 1,200,000 | target pool per country during training |
| `TOPK` | 30 | 40 | 40 | candidates retrieved per S1 entity |
| `CHUNK_S1` | 2,000 | 3,000 | 4,000 | S1 rows per sparse matmul block |
| `TARGET_SHARD` | 700,000 | 2,000,000 | 4,000,000 | targets held in memory at once |

`TARGET_SHARD` is the memory safety valve. Peak RAM during retrieval is set by one shard, not by the
country, so a 6M-target country is no more dangerous than a 1M-target one — it just takes six passes
instead of one. If you OOM anyway, halve it before touching anything else.

### Reading the RAM meter

Every phase boundary prints:

```
  [ram] US retrieved                    rss= 18.3G  free= 29.1G / 51.0G
```

Colab does not warn you before an OOM kill; the kernel simply dies. Watching `free` shrink across
phases is the only advance notice you get. If it drops under about 4 GB, stop and halve
`TARGET_SHARD` and `MAX_TARGETS`.

### Things that will bite you

**`Run all` after a partial run.** Stale globals from a previous run — especially `packs` and
`model` — change what the section 12 checkpoint cell does. Use **Restart and run all**.

**Editing section 1 without re-running it.** `CFG` is read at call time by most functions, but the
smoke defaults are applied inside the cell. Changing `SMOKE` and running only section 12 will not do
what you expect.

**`rapidfuzz` missing.** Section 0 tries to install it and section 6 degrades gracefully if the
import fails, which drops three edit-distance features. That is fine — as long as it is consistently
present or consistently absent. If it were available during training and missing during inference,
the feature columns would silently shift by three and the model would score garbage. Section 12
guards against exactly this and raises a clear error rather than producing a bad submission, so if
you see that error, install `rapidfuzz` and re-run from section 9.

**No external lookups.** The contest disqualifies any use of external databases, APIs, geocoders, or
internet data augmentation for resolving entities. The transliteration table in section 4 is
hand-written and static for this reason, and there is no geocoding anywhere in the pipeline. Do not
add any — not even "just to normalise the addresses".
