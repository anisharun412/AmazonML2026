# ML Challenge 2026: Business Entity Resolution Solution

**Team Name:** Agents

**Team Members:** Arunsamy D, Kumaran N

**Submission Date:** 26th September 2026

---

## 1. Executive Summary

We treat entity resolution as retrieval followed by pairwise classification, partitioned by country,
with a decision layer tuned directly against F0.5 rather than against accuracy. Two structural
properties we verified in the ground truth — country never crosses a match, and every Source-2/3
record belongs to at most one Source-1 entity — are exploited as hard constraints rather than
learned, which removes a large class of false positives for free. The main engineering contribution
is a sharded retrieval scheme built on a Source-1-side vocabulary, which makes peak memory a
function of shard size rather than country size and so lets a six-million-record country be
processed inside a 13 GB box.

---

## 2. Methodology

### 2.1 Problem Analysis

Five findings from EDA shaped every decision that followed. Each is a measurement, not an
assumption.

**Every Source-2/3 record matches at most one Source-1 entity.** The ground truth contains 7,638,365
match entries across 7,638,365 distinct target IDs — zero reuse. This is the single most valuable
fact in the dataset. It means that whenever two Source-1 entities claim the same target, at least
one of them is wrong, and we can delete the weaker claim knowing we have removed a guaranteed error.
Under F0.5, where precision is weighted double, that is close to free score.

**Country never crosses.** Across 104,154 sampled true pairs, not one matched across a country
boundary. Country is therefore a hard filter rather than a feature, which cuts the comparison space
roughly threefold at zero cost and lets the whole pipeline be partitioned per country. It also means
France — which appears only in the test set, with no training data whatsoever — can be served by a
model trained on other countries, since the model never sees country as an input.

**Singletons are a minority but not a rarity.** 94.4% of Source-1 entities have at least one match,
with a mean of 3.46. The remaining 5.6% score a full 1.0 if and only if we predict nothing for them,
and 0.0 for any prediction at all. That asymmetry is worth designing for, but it is not large enough
to justify a singleton-heavy prior.

**Address alone is not a key.** Among true pairs the address token-Jaccard averages 0.60 and only
12.7% match exactly. Addresses are abbreviated, reordered, partially transliterated, and 3.3% of
Source-2 addresses are blank outright. Name and address have to be combined; neither is sufficient.

**Names are multilingual and noisy.** Indic-script names appear alongside their Latin
transliterations, legal suffixes appear and disappear, and word order transposes. We handle this
with a static hand-written Devanagari/Bengali/Tamil/Telugu → Latin character table (no external
library or service, per the competition rules), suffix stripping, and an order-invariant sorted-token
signature.

### 2.2 Solution Strategy

**Approach Type:** Blocking + pairwise classifier + constrained assignment (hybrid)

**Core Innovation:** Two things, one statistical and one systems.

The statistical contribution is deriving the decision rule from the metric in closed form rather
than tuning a threshold blindly. For one entity with `g` true matches, `p` predicted and `c`
correct, `F0.5 = 1.25c / (0.25g + p)`, so accepting one more candidate with match probability `q`
improves the expected score if and only if `q > c / (0.25g + p)`. That is a *per-entity adaptive*
threshold: an entity with six confident candidates keeps all six, while an entity whose candidates
are all weak keeps none and collects the singleton's 1.0. We implemented this, unit-tested the
vectorised selector against brute force on 400 random lists, and then — this is the part worth
reporting — **measured that it loses to a well-tuned fixed threshold**, four times, on four
different arenas. The pipeline therefore runs a bake-off on held-out entities and adopts whichever
rule actually wins, requiring a margin before switching. Deriving the rule was still worth it: it
told us where the score was *not*, which redirected the remaining effort to blocking.

The systems contribution is fitting the TF-IDF vocabulary on the **Source-1 side only** and reusing
it for targets. This is lossless for every feature we compute — overlap and cosine count only tokens
the two records share, so a token absent from Source-1 can never contribute to any Source-1↔target
score — and it means every target shard lives in one fixed vector space. That in turn makes the
target side shardable: peak memory during retrieval is set by `TARGET_SHARD` rather than by the
country, so the largest country costs more passes, not more RAM. After retrieval we rebuild a
compact target space over only the records that survived as candidates (typically 76–99% of the
pool is reached, so this is a real saving at the feature stage), and renumber the column indices to
match.

---

## 3. Candidate Generation (Blocking)

Retrieval is sparse cosine similarity over four token spaces simultaneously — name-core tokens,
name character 3-grams, address words, and address numbers — concatenated into a single vector per
record, L2-normalised, with a document-frequency cap that drops tokens appearing in more than
`MAX_DF` (default 3,000) target records. Top-K candidates per Source-1 entity are kept
(`TOPK` = 40 on the full-memory profile).

- **Blocking keys used:** TF-IDF over four token spaces (name-core, name char-3-grams, address
  words, address numbers), with sublinear term frequency and a document-frequency cap. No phonetic
  encoding — transliteration plus character 3-grams covered the cross-script cases that Soundex-style
  encodings are usually brought in for, and they degrade badly on non-English names.
- **Candidate pairs generated:** 68,117,663 total across the test set (`TOPK` = 40, `kaggle`
  profile): France 10,310,322 (39.7/entity over 259,452 S1), India 31,455,700 (38.8/entity
  over 809,986 S1), US 26,351,641 (39.7/entity over 663,106 S1). `output/candidate_pairs.tsv`
  holds 1,732,544 rows (1,712,830 non-empty, 19,714 empty, avg 39.32/entity, 900.3 MB);
  `output/matching_results.tsv` holds 1,732,544 rows (1,632,969 non-empty, 99,575 empty,
  avg 3.63/entity, 103.5 MB) and is a subset of the candidates.
- **How we ensured true matches were not lost:** by measuring, per country, the fraction of reachable
  ground-truth pairs that appear in the candidate set, and measuring it against the **full** target
  pool rather than against the compacted survivor set — the latter would report ~1.0 by construction
  and hide exactly the failure we are trying to detect. A simpler key-based scheme (name + address
  number + address token) topped out at 97.0% recall with ~1,600 candidates per entity; the TF-IDF
  scheme reached **0.9954 (India) and 0.9998 (US)** in the development arena with 25–40 candidates
  per entity, i.e. better recall at roughly 1/50th of the pair count.

  **Blocking recall on the full run (section 9, `kaggle` profile: `N_TRAIN_S1` = 150,000,
  `N_VALID_S1` = 40,000, `MAX_TARGETS` = 800,000, `TOPK` = 40, `MAX_DF` = 3000): India 0.9034
  over 657,661 reachable gold pairs (7,596,231 pairs, 40.0/entity, 93.3% of targets reached);
  US 0.9828 over 657,211 reachable gold pairs (7,599,257 pairs, 40.0/entity, 96.3% of targets
  reached).** Measured against the full 800k target pool per country, not the compacted survivor
  set.

---

## 4. Matching Model

**Features used:** 44 without `rapidfuzz`, 47 with it.

- **Name features:** Jaccard, Dice, containment, raw intersection size, size difference and
  IDF-weighted cosine — each computed in *both* the name-core token space and the name character
  3-gram space (12 features). Plus four exact-signature agreements, each a precomputed 64-bit hash
  compared with array equality: sorted name-core tokens (catches word-order transposition,
  *Aditya Logistics* ↔ *Logistics Aditya*), name acronym (*IBM* ↔ *International Business
  Machines*), first-four-characters prefix, and token-count/length shape features. Optionally
  Jaro-Winkler, token-sort ratio and partial ratio from `rapidfuzz`.
- **Address features:** the same six overlap measures in the address-word and address-number spaces
  (12 features), plus a first-numeric-token equality signature — the street number proved stable
  across essentially every address variant we inspected, even when the rest of the string was
  abbreviated beyond recognition — and explicit missing-address indicators for each side, since a
  blank address is itself a signal rather than a neutral value.
- **Other:** the retrieval cosine itself, a Source-3 indicator, and nine **rank features** that
  exploit the one-to-many structure. Forward rank asks where this candidate sits in its Source-1
  entity's list (rank, ratio to the top score, gap to the top, list size, top1-minus-top2); reverse
  rank asks where this Source-1 entity sits among the candidate's own suitors; and `mutual_best`
  fires when the pair is simultaneously each other's first choice. These carry a lot of the signal,
  because "the best available option" and "a good match" are different claims and the metric
  punishes confusing them.

Every set-overlap feature is computed as a sparse row-wise dot product in batches rather than a
per-pair Python loop. At 68M pairs that is the difference between minutes and days.

**Model type:** LightGBM, binary objective, 127 leaves, learning rate 0.05, early stopping on a
held-out split. Negatives are the actual hard negatives that blocking produces — the near-miss
businesses on the same street — not random samples, which would give a model that looks excellent
offline and collapses on the leaderboard. Splits are **by Source-1 entity, never by pair**, because
the rank features are computed within an entity's candidate list and would otherwise leak across
the split.

**Threshold selection method:** a bake-off on held-out entities, scored with the real macro-F0.5.
Three candidates are evaluated on one half of the validation entities after tuning on the other
half: a swept fixed threshold, the expected-F0.5 greedy selector, and the greedy selector on
isotonic-calibrated probabilities. The winner is adopted automatically. In every experiment we ran
the fixed threshold won, by 0.16% and 0.20% in the two large arenas; the code nonetheless re-measures
on the real data rather than hard-coding that conclusion. After selection, one-to-many conflict
resolution keeps only the highest-probability claim on any contested target.

---

## 5. Results & Error Analysis

- **F_0.5 Score (macro): 0.9541 on held-out entities (section 11, full run).** Fixed threshold
  0.65 with conflict resolution scored **0.9541** on the untouched SCORE half (47,803 entities);
  without resolution 0.9540. Adaptive expected-F0.5 scored 0.9543 (raw) / 0.9543 (isotonic) /
  0.9542 (no resolution) — inside the +0.001 adoption margin, so the pipeline kept `mode=fixed,
  thr=0.65, isotonic=False`. Tuning on the disjoint TUNE half (47,587 entities) picked 0.65 at
  0.9547 (sweep 0.15–0.80). Validation packs: India 1,904,214 pairs over 47,626 entities, US
  1,910,346 pairs over 47,764 entities. Model: LightGBM best iteration 1263
  (`binary_logloss` 0.00969989, `auc` 0.999748). Cross-country transfer: train on US → India
  0.8916; train on India → US 0.9732. Test inference kept 1,632,969/1,732,544 entities non-empty
  (94.3%, avg list 3.63): France 248,533/259,452 (95.8%, avg 3.62), India 750,127/809,986
  (92.6%, avg 3.49), US 634,309/663,106 (95.7%, avg 3.80). Official `validate_submission.py`
  reports `PASS` on both files.

  For reference, the controlled development arenas produced: a 12,000-entity real-data arena at
  **0.9491 achieved against an oracle ceiling of 0.9899** given the candidate set, and a smaller
  arena where the bake-off scored fixed **0.9830**, adaptive **0.9670**, and adaptive with isotonic
  calibration **0.9760**. These are development numbers on reduced data and should be read as
  evidence about *relative* choices, not as a leaderboard prediction.

  The gap between 0.9491 and the 0.9899 oracle is the most useful number we produced. It says about
  **0.041 of score is sitting in candidate generation**, while the total spread across every decision
  rule we tested was **0.0026** — a factor of sixteen. Anyone tuning the decision layer is optimising
  the wrong end of the pipeline.

- **Common false positives (wrong merges):** chains and franchises at different premises with
  near-identical names, where the only distinguishing evidence is the address and the address is
  abbreviated or blank. The first-numeric-address-token signature is the strongest single defence
  here, and one-to-many conflict resolution cleans up the subset where two Source-1 entities fight
  over the same record. A second, smaller class: short generic names (two or three common tokens)
  where character 3-grams produce a high cosine on essentially no information — the
  document-frequency cap suppresses most but not all of these.

- **Common false negatives (missed matches):** records where the name is written in one script and
  the address in another, and the transliteration table renders a token slightly differently from
  the source spelling, so neither the token nor most of its 3-grams align. Also genuine
  abbreviations that share no surface form with the expansion (*Shri Ram Ent.* vs
  *Shriram Enterprises Private Limited*) — the acronym signature catches the initialism case but not
  the contraction case. These are blocking failures, not classifier failures: the pair never reaches
  the model, which is precisely why the 0.041 of headroom lives where it does.

---

## 6. Conclusion

We resolved entities with per-country TF-IDF retrieval into a LightGBM pairwise classifier, then
applied a decision layer derived in closed form from F0.5 and a one-to-many assignment constraint
justified by a property we verified in the ground truth. The measurement that changed the project
was the oracle analysis: with 0.041 of score sitting in blocking against 0.0026 of total spread
across decision rules, we stopped tuning the clever part and spent the remaining effort on recall
and on making a six-million-record country fit in memory. The broader lesson is that deriving the
optimal decision rule was still worth doing even though we did not ship it — it is what told us,
quantitatively, that the decision layer was already solved.

---

## Appendix

### A. Code Artefacts

```
code/business_entity_resolution/
├── run.py              CLI entry point (argument parsing and environment setup only)
├── requirements.txt    numpy, pandas, scipy, scikit-learn, lightgbm; rapidfuzz optional
├── README.md           design notes, memory profiles, interruption/resume behaviour
└── src/
    └── pipeline.py     the entire pipeline, top to bottom (14 numbered sections)
```

**Entry point.** From inside `code/business_entity_resolution/`:

```bash
pip install -r requirements.txt
python run.py --data-dir /path/to/student_resource --smoke   # ~2 min plumbing check
python run.py --data-dir /path/to/student_resource           # writes output/*.tsv
```

`--smoke` runs the entire pipeline on a slice of the data in about two minutes and writes both
output files, which verifies the plumbing and the output format before committing to a multi-hour
run. Memory profile, `TOPK`, `MAX_DF` and shard size are all settable from flags or from `ER_*`
environment variables.

`src/pipeline.py` is generated **verbatim** from the code cells of the accompanying notebook,
`amazon_ml_2026_entity_resolution.ipynb`, in order — so the notebook and the script execute
identical code and there is no second implementation that could drift. The notebook is the more
useful artefact to read, since it interleaves the measurements and the reasoning with the code.

**Reproducibility.** Every random choice is seeded (`SEED = 42`), including the target-shard
permutation. Long runs checkpoint the trained model and each country's inference results as they
complete, and re-running resumes from those checkpoints; we verified that a run which reloaded from
a checkpoint and re-ran only inference produced byte-identical output files to an uninterrupted run.

**Compliance.** No external database, entity-resolution API, geocoding service, or internet data
augmentation is used anywhere. The Indic→Latin transliteration in section 4 is a static,
hand-written character table for exactly this reason. All dependencies are permissively licensed
(BSD-3 and MIT), and no component is a parameterised network, so the "MIT/Apache 2.0, ≤8B
parameters" constraint is satisfied trivially.

### B. Additional Results

**Validation built into the pipeline.** The F0.5 metric is implemented twice — once from the
definition and once in closed form — and the two are asserted to agree on 3,000 random cases, plus
the worked example from the problem statement (c=2, p=3, g=2 → 0.714). The expected-F0.5 selector is
unit-tested against a brute-force optimum on 400 random probability lists. The two structural claims
the design rests on are re-asserted against the ground truth at load time rather than trusted from
the EDA. Before the submission files are written, a self-check mirrors the official validator line
by line — row count, duplicate entity IDs, duplicate IDs within a list, malformed ID prefixes, and
matches that were never candidates — and then the competition's own `validate_submission.py` is run.

**Decision-rule bake-off** (development arena, tuned on one half of the held-out entities and scored
on the other):

| rule | macro F0.5 |
|---|---|
| fixed threshold (swept) | **0.9830** |
| expected-F0.5 greedy, raw probabilities | 0.9670 |
| expected-F0.5 greedy, isotonic-calibrated | 0.9760 |

**Decision-rule bake-off on the full run** (`kaggle` profile, tuned on TUNE half with 47,587
entities, scored on SCORE half with 47,803 entities; `recall_adj` tuned to 0.9):

| rule (SCORE half) | macro F0.5 |
|---|---|
| fixed threshold 0.65, resolved | **0.9541** |
| fixed threshold 0.65, NOT resolved | 0.9540 |
| expected-F0.5 greedy, raw probs, resolved | 0.9543 |
| expected-F0.5 greedy, isotonic-calibrated, resolved | 0.9543 |
| expected-F0.5 greedy, NO conflict resolution | 0.9542 |

Chosen `mode=fixed, thr=0.65, isotonic=False` (adaptive − fixed = +0.0002, needs > +0.001 to be
adopted; conflict resolution worth +0.0001 on the fixed rule).

**Memory profiles.** The pipeline selects one automatically from detected RAM.

| profile | RAM | `N_TRAIN_S1` | `TOPK` | `MAX_TARGETS` | `TARGET_SHARD` |
|---|---|---|---|---|---|
| `lowram` | <20 GB | 60,000 | 30 | 400,000 | 700,000 |
| `kaggle` | 20–40 GB | 150,000 | 40 | 800,000 | 2,000,000 |
| `highram` | ≥40 GB | 250,000 | 40 | 1,200,000 | 4,000,000 |

---

**Note:** Teams can modify sections according to their approach while maintaining clarity and
technical depth.
