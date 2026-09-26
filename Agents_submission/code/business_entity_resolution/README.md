# Business Entity Resolution — Amazon ML Challenge 2026

Matches each Source-1 business entity against the Source-2 and Source-3 pools, producing
`output/matching_results.tsv` and `output/candidate_pairs.tsv`.

## Quick start

```bash
pip install -r requirements.txt
python run.py --data-dir /path/to/student_resource --smoke     # ~2 min plumbing check
python run.py --data-dir /path/to/student_resource             # the real run
```

`--data-dir` is the directory containing `dataset/` and `utils/`. It can be omitted if
`student_resource/` sits beside this package, under `/content`, or under `/kaggle/input` — the
pipeline searches those locations, and will unzip a `*student_resource*.zip` from Google Drive if
it is running in Colab.

Run `--smoke` first. It reads a slice of the data and shrinks every size knob, so it completes in
a couple of minutes and still exercises every line of the pipeline end to end, including the output
writers and both validators. The scores it prints are meaningless; the point is that the plumbing
works before you spend hours on a full run.

Full CLI (all flags map to `ER_*` env vars in `src/pipeline.py`):

```bash
python run.py --data-dir /path/to/student_resource --out output --work ./work \
  --profile kaggle --topk 40 --max-df 3000 --target-shard 2000000
python run.py --help   # lists --smoke, --no-resume and every knob above
```

The reference full run used `--profile kaggle` (auto-selected on 31.3 GB RAM, 4 CPUs):
`N_TRAIN_S1=150,000`, `N_VALID_S1=40,000`, `MAX_TARGETS=800,000`, `TOPK=40`, `MAX_DF=3000`,
`TARGET_SHARD=2,000,000`, `SEED=42`, `rapidfuzz` available (47 features).

## Outputs (tab-separated, as specified in `student_resource/README.md`)

Both files go to `--out` (default `./output`), one row per Source-1 test entity, IDs comma-separated
with no spaces or quoting, empty string for no matches/candidates, S2-/S3- IDs only, no duplicates.
Every ID in `matching_results.tsv` is a subset of `candidate_pairs.tsv`.

- `matching_results.tsv`: `source1_entity_id<TAB>matched_entity_ids` — the scored submission.
- `candidate_pairs.tsv`: `source1_entity_id<TAB>candidate_entity_ids` — the exact set fed to the
  matching model at inference (last blocking stage), used to audit recall ceiling.

Reference full-run outputs (`amazon-ml-2026.log`, `kaggle` profile):

| file | rows | non-empty | empty | avg list | size |
|---|---|---|---|---|---|
| `matching_results.tsv` | 1,732,544 | 1,632,969 (94.3%) | 99,575 | 3.63 | 103.5 MB |
| `candidate_pairs.tsv` | 1,732,544 | 1,712,830 | 19,714 | 39.32 | 900.3 MB |

Per country (candidates / matches): France (259,452 S1) 10,310,322 candidates (39.7/entity),
248,533 matched non-empty (95.8%, avg 3.62); India (809,986 S1) 31,455,700 candidates
(38.8/entity), 750,127 matched non-empty (92.6%, avg 3.49); US (663,106 S1) 26,351,641
candidates (39.7/entity), 634,309 matched non-empty (95.7%, avg 3.80). Total candidates
68,117,663. Training blocking recall on the same run: India 0.9034 (657,661 reachable pairs),
US 0.9828 (657,211 reachable pairs); held-out macro-F0.5 0.9541 (fixed 0.65, resolved).

## Validation

The pipeline runs two checks automatically at the end of section 13: an internal self-check
(row count, duplicate entity IDs, duplicates within a list, malformed `S2-`/`S3-` prefixes,
matches that were never candidates) followed by the official validator. To re-run the official
check manually from `student_resource/`:

```bash
python3 utils/validate_submission.py \
  --matching output/matching_results.tsv \
  --candidate output/candidate_pairs.tsv \
  --test-dir dataset/test
```

The reference run printed `PASS - files look submittable` and `PASS — no blocking issues found.
Safe to submit.` (exit 0). Add `--check-ids` to also verify every matched/candidate ID exists in
the test set (slower, more RAM).

## Layout

```
business_entity_resolution/
├── run.py              CLI entry point (argument parsing and environment setup only)
├── requirements.txt
├── README.md
└── src/
    └── pipeline.py     the entire pipeline, top to bottom
```

`src/pipeline.py` is **generated verbatim** from the code cells of
`amazon_ml_2026_entity_resolution.ipynb`, in order. The notebook and the script therefore execute
identical code — there is no second implementation that could drift out of sync. To change the
pipeline, change the notebook and regenerate.

The module is deliberately a single flat script rather than a package of importable units. It is a
batch job whose stages share a large amount of state (sparse matrices, index arrays, a fitted
vocabulary), and threading that state through a module boundary would have bought abstraction we
never use at the cost of a second code path to verify.

## What the pipeline does

```
per country  ->  TF-IDF retrieval over four token spaces  ->  top-K candidates
             ->  44 pairwise features (47 when `rapidfuzz` is available) + rank features
             ->  LightGBM binary classifier  ->  calibrated probabilities
             ->  decision layer (fixed threshold vs expected-F0.5 greedy, measured)
             ->  one-to-many conflict resolution
             ->  matching_results.tsv + candidate_pairs.tsv
```

Fourteen numbered sections, in this order:

| § | What it does |
|---|---|
| 0 | dependency check, RAM detection, data staging |
| 1 | configuration, chosen from a memory profile |
| 2 | the F0.5 metric, implemented twice and cross-checked |
| 3 | loading, plus the two structural assertions the design rests on |
| 4 | normalisation and static Indic→Latin transliteration |
| 5–6 | candidate generation and feature engineering |
| 7 | the decision layer |
| 8 | the per-country pipeline (sharded retrieval, compact target space) |
| 9–10 | training-set assembly and LightGBM |
| 11 | decision bake-off on held-out entities |
| 12 | test inference, with checkpoint/resume |
| 13 | writing and validating the submission |
| 14 | tuning notes |

Three design decisions carry most of the weight:

**Country is a hard filter.** Measured on 104,154 sampled true pairs: zero cross-country matches.
Everything is partitioned by country, which cuts the search space roughly threefold for free and
lets a country with no training data at all (France appears only in test) be handled by a model
trained elsewhere.

**Every Source-2/3 record belongs to at most one Source-1 entity.** Measured: 7,638,365 ground-truth
match entries, 7,638,365 distinct IDs, zero reuse. So when two Source-1 entities claim the same
target, at least one is wrong, and keeping only the higher-probability claim deletes a
guaranteed-error prediction. Under F0.5, where precision counts double, that is close to free score.

**Fit the vocabulary on the Source-1 side.** Overlap and cosine features only ever count tokens the
two records *share*, so a token absent from Source-1 can never contribute to any Source-1↔target
score — dropping it is lossless. It is also what makes target sharding possible, since every shard
then lives in one fixed vector space. Peak memory during retrieval is set by one shard rather than
by the size of the country, which is what keeps a 6M-target country inside a 13 GB box.

## Memory

A profile is selected from the detected RAM; override with `--profile`.

| profile | RAM | `N_TRAIN_S1` | `TOPK` | `MAX_TARGETS` | `TARGET_SHARD` |
|---|---|---|---|---|---|
| `lowram`  | <20 GB | 60,000 | 30 | 400,000 | 700,000 |
| `kaggle`  | 20–40 GB | 150,000 | 40 | 800,000 | 2,000,000 |
| `highram` | ≥40 GB | 250,000 | 40 | 1,200,000 | 4,000,000 |

Every phase boundary prints resident size and headroom. If free memory drops below a few GB, halve
`--target-shard` before touching anything else; it trades passes for peak memory and changes
nothing about the result.

## Interruption

Long runs checkpoint as they go. The trained model and the chosen decision rule are written to
`--work` (default `./work`) at the start of inference, and each country's results are written there
as an atomic fragment the moment that country finishes. Re-running resumes: countries with a
complete fragment are skipped, and a fragment whose row count does not match the expected entity
count for that country is discarded and recomputed rather than trusted.

Point `--work` at durable storage if the machine can be recycled. Verified end to end: a run that
reloaded from a checkpoint and re-ran only inference produced byte-identical output files.

## Configuration

Any configuration key can be overridden from the environment with an `ER_` prefix — `ER_TOPK=60`,
`ER_MAX_DF=5000`, `ER_PROFILE=highram`, `ER_SMOKE=0`. This is how `run.py` passes its flags through,
and it is the easiest way to sweep a parameter without editing anything.

The two worth sweeping are `TOPK` and `MAX_DF`. In a controlled experiment the oracle ceiling given
the candidate set was 0.9899 against 0.9491 achieved — about 0.041 of headroom sitting in candidate
generation — while the total spread across every decision rule tested was 0.0026. Blocking is where
the remaining score is.

## Requirements and licensing

Python 3.9+. NumPy, pandas, scikit-learn (BSD-3), SciPy (BSD-3), LightGBM (MIT); `rapidfuzz` (MIT)
is optional and adds three edit-distance features, with a guard that refuses to run inference if it
was present during training but not now, since that would silently misalign the feature columns.

No component is a parameterised network, so the "MIT/Apache 2.0, ≤8B parameters" constraint is
satisfied trivially.

**No external data is used.** There are no database lookups, no entity-resolution APIs, no
geocoding, and no internet augmentation anywhere in the pipeline. The transliteration table in
section 4 is hand-written and static for exactly this reason.
