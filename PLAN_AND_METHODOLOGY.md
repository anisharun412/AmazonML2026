# Amazon ML Challenge 2026 — Business Entity Resolution
## Run plan and methodology

**Written:** 2026-09-26, 07:45 IST. **Deadline:** ~2026-09-27. Roughly **24–30 hours remain**, which
changes the plan materially: there is no longer time for open-ended experimentation. Everything below
is ordered so that you have a *valid, submittable* pair of TSV files within the first four hours, and
every hour after that only improves a score you already banked.

---

## 1. The single most important thing to understand about this competition

The metric is **F0.5, macro-averaged over Source-1 entities**, and it is not the metric most people
will optimise by reflex. Three consequences fall out of it, and together they are worth more than any
model architecture choice.

**Precision is weighted four times as heavily as recall.** From the closed form
`F0.5 = 1.25·c / (0.25·g + p)` — where `c` is correct predictions, `g` is the gold-set size, and `p`
is the predicted-set size — adding a wrong ID costs you roughly four times what missing a right one
does. A prediction of one correct ID out of two gold scores 0.833; a prediction of both gold IDs plus
one wrong scores 0.714. **Being shy beats being greedy.** Most teams will tune for F1 habits and
over-predict.

**Macro-averaging makes every entity count equally.** An entity with 40 true matches contributes
exactly as much to your score as a singleton with zero. There is no reward for getting the big
clusters right at the expense of the small ones, which is the opposite of what pairwise-accuracy
intuition suggests.

**Singletons are free points, and free losses.** 5.58% of Source-1 entities have no match at all. An
empty prediction on those scores a perfect 1.0. A single wrong ID scores 0.0. So roughly 1 in 18
entities is a coin flip you win by *doing nothing* — and any model that never predicts empty forfeits
~5.6 percentage points of the ceiling before it starts. This is why the decision layer in the
notebook can output an empty set, and why that must not be "fixed."

---

## 2. What has already been established, with evidence

These are measurements from the actual data, not assumptions. They are load-bearing — the pipeline
is designed around them, so if any turns out wrong the design should change.

| Finding | How it was verified | Why it matters |
|---|---|---|
| Every S2/S3 record matches **at most one** S1 entity | 7,638,365 ground-truth entries → 7,638,365 distinct IDs, zero repeats | Licenses the conflict-resolution step: when two S1 entities claim the same target, at most one can be right, so keep the higher-probability claim and drop the other. Measured **+0.0012 macro F0.5**. |
| **Country never crosses** a true pair | 0 cross-country pairs in 104,154 sampled ground-truth pairs | Country is a *lossless* hard filter. Partitioning by country cuts the candidate space by orders of magnitude at zero recall cost. This is the single biggest efficiency win available. |
| 94.4% of S1 entities have ≥1 match; mean cluster 3.46; **5.58% singletons** | Ground-truth distribution | Sets the expected list length and confirms singletons are worth explicit handling. |
| Blocking ceiling: **97.0% recall at ~1.6k candidates/S1** | name + address-number + address-token inverted index | Recall above this is unreachable downstream. This is the real bottleneck (see §6). |

**France appears in test but not in train.** There is no way to validate on it directly, so the
notebook simulates it: train on one country, evaluate on a fully held-out other country. If that
transfer drop is small, the features are genuinely language-agnostic and France should behave. If it
is large, that is your signal to lean on script-independent features (numeric address tokens,
character n-grams) and away from anything that has silently memorised country-specific vocabulary.

---

## 3. Architecture, and why each layer earns its place

Four layers, each one narrowing the space:

**Country partition** — a hard filter, justified by the 0/104,154 measurement above. Free.

**Blocking / candidate generation** — an inverted index over name tokens, character 3-grams, address
word tokens and address numbers, with document-frequency capping so that generic tokens ("services",
"road") do not produce million-row postings lists. Scored by TF-IDF cosine, truncated to top-K.
Character 3-grams buy typo tolerance; sorted-token signatures catch word-order transposition;
numeric address tokens are the strongest language-independent signal in the dataset.

**Pairwise scoring** — LightGBM binary classifier over similarity features. Critically, it is
trained on *the candidates blocking actually produced*, so its negatives are the genuine near-misses
it will face at inference — the other three businesses on the same street — rather than easy random
negatives that would make it look excellent offline and collapse on the leaderboard.

**Decision layer** — converts probabilities into a set per entity, and this is where the F0.5
structure gets exploited. Details in §5, including an honest account of what did and did not work.

A note on feature design: the rank features (`cand_rank`, `rev_rank`, `mutual_best`, `cos_over_top1`)
exploit the one-to-many structure directly. "Is this target's best claimant me?" is a much sharper
signal than raw similarity, because it is *comparative* — it asks whether anyone else has a better
claim, which is exactly the question the conflict-resolution step will later answer.

**Fair-play note:** the transliteration table is a hand-written static character map, not a library
lookup, and there is no geocoding anywhere in the pipeline. The rules prohibit external data lookup,
commercial ER APIs, government registries, **and geocoding APIs for address normalisation**
explicitly. Everything here is computed from the provided files alone.

---

## 4. Hour-by-hour run order

The ordering principle: **get a valid submission early, then improve monotonically.** Never be in a
position where the deadline arrives and you have nothing to upload.

### Hours 0–1 — Smoke run, end to end
Open the notebook, set `CFG["SMOKE"] = True`. This runs the entire pipeline on a small slice and
writes both TSVs. It exists to prove the plumbing works, not to score well. Then run the official
validator cell. **Do not proceed until both files pass validation.** A pipeline that produces a
malformed file at hour 30 is worth zero.

### Hours 1–4 — First real submission
Set `SMOKE = False`, `N_TRAIN_S1` to whatever your RAM allows (start ~150k), run to completion,
submit. You now have a banked score. Everything from here is upside.

Record in a scratch file: blocking recall per country, validation macro F0.5, chosen decision mode,
and the public leaderboard result. You will want this comparison later and you will not remember it.

### Hours 4–12 — Raise the ceiling, not the model
Read the per-country blocking recall the notebook prints. **If it is below ~0.95, every hour spent on
the model is wasted** — the ceiling binds. Raise `TOPK`, then `MAX_DF`, and re-measure. This is the
highest-return work available and §6 explains why.

### Hours 12–20 — Model and decision layer
Only now: more training entities, LightGBM depth and rounds, the decision bake-off. Re-run the
cross-country transfer check; if France-proxy transfer degrades after a change, revert it regardless
of what the in-country validation says.

### Hours 20–26 — Package and document
Build the submission zip (§7), fill `Documentation_template.md`, and do a **clean end-to-end rerun
from a fresh kernel**. Notebooks accumulate state; the run that produced your best files may not be
reproducible. Judges weight reproducibility, and a pipeline that only works in your session is a
liability.

### Final 4 hours — Freeze
No code changes. Verify the zip structure, verify both TSVs open and validate, submit. Deliberately
leave this buffer empty: uploads fail, portals get slow, laptops sleep.

---

## 5. The decision layer — including a result that did not go my way

The theoretically attractive move is to exploit the closed form directly. For a given entity with
candidate probabilities sorted descending, the expected F0.5 of keeping the top `k` is estimable, so
you can choose `k` per entity rather than applying one global threshold. Entities with one confident
match keep one; entities with five plausible matches keep more; entities with nothing convincing keep
**none**, which is exactly the singleton behaviour the metric rewards. That rule is implemented as
`select_expected_f05`, and it is verified correct against brute force across 3,600 shuffled
multi-group cases.

**It lost.** Twice, on real data, in two independent arenas:

| Experiment | Tuned fixed threshold | Adaptive expected-F0.5 | Delta |
|---|---|---|---|
| 5k-entity arena (threshold tuned on the scoring set) | 0.9435 | 0.9420 | −0.16% |
| 12k-entity arena (threshold tuned on a **disjoint** split) | 0.9491 | 0.9471 | −0.20% |

The second run exists because the first was not a fair fight: the threshold had been tuned on the
same entities it was scored on, while the adaptive rule has no tuned parameters at all. Correcting
that should have narrowed the gap. It slightly widened it, which means the finding is real rather
than an artifact of the protocol.

**The likely mechanism** is visible in the logloss: 0.025 on the scoring split. The classifier is
extremely confident, and when probabilities sit near 0 or 1 the argmax of expected F0.5 and a plain
threshold pick the same set anyway. The adaptive rule's flexibility buys nothing in that regime while
it still pays a small approximation cost for estimating the gold-set size. Its advantage should
appear only where the classifier is genuinely uncertain.

That caveat is worth taking seriously rather than as consolation: the real test set has a candidate
pool two orders of magnitude larger, harder near-misses, and an entirely unseen country. The
classifier will be less confident there than in either arena. So the adaptive rule may yet win — but
**it has to prove it on your data**, and the notebook is set up to make it prove it.

Two further results, both robust across runs: the threshold is remarkably **flat** (0.5 and 0.65
scored 0.9492 and 0.9491 — essentially identical), so threshold tuning is not where the points are.
And **conflict resolution consistently helps**, by +0.0012 and +0.0005 in the two runs. That one is
not in doubt.

**How the notebook acts on this.** It does not hard-code a winner. It splits the held-out entities
into a tune half and a score half, tunes the threshold on the first, reports everything on the
second, and sets `BEST_MODE` from the result — but requires the adaptive rule to win by a **margin of
+0.001** before adopting it. Two experiments favour the simpler rule, so ties and noise should go to
the simpler rule. Trust that cell's output over this document and over my own expectations.

---

## 6. Where the score actually lives

The most important number from those experiments was not the comparison. It was the **oracle ceiling
of 0.9899** — the score achievable with a *perfect* decision rule given the candidate set that
blocking produced.

| Quantity | Value |
|---|---|
| Best decision rule measured | 0.9491 |
| Oracle ceiling given the same candidates | 0.9899 |
| **Headroom from better blocking** | **+0.0409** |
| Spread between best and worst decision rules tested | 0.0026 |

The blocking headroom is **sixteen times** the entire spread between the best and worst decision
rules. That ratio is the whole strategy: candidates blocking never generated cannot be recovered by
any model downstream, at any threshold, with any amount of tuning. Blocking recall in that run was
0.9726, and every point of it converts almost directly into score.

So when you have a spare hour, spend it on `TOPK` and `MAX_DF`, not on LightGBM hyperparameters.
Most teams will do the opposite.

---

## 7. Submission package

```
submission.zip
├── output/
│   ├── matching_results.tsv        # scored
│   └── candidate_pairs.tsv         # audited for recall ceiling / reduction ratio
├── code/business_entity_resolution/
│   ├── src/                        # the notebook + any extracted modules
│   ├── README.md                   # how to reproduce, start to finish
│   └── requirements.txt            # pinned versions
└── Documentation_template.md       # filled in
```

Format requirements, all enforced by the self-check cell before you spend a submission: tab-separated
with exactly two columns; comma-joined ID lists with no spaces and no quoting; **one row per test S1
entity including the ones you predict empty for**; no duplicate S1 IDs; no duplicate IDs within a
list; S2/S3 IDs only, never an S1 ID.

Constraint check: any model in the final pipeline must be **MIT or Apache-2.0 licensed and ≤8B
parameters**. LightGBM is MIT and is not a parameterised model in the relevant sense, so the current
pipeline is comfortably compliant.

---

## 8. Time sinks to refuse

**Deep learning embeddings.** A cross-encoder or sentence-transformer would likely add something, but
not within 24 hours, and not against a pipeline whose bottleneck is blocking recall rather than
scoring quality. The opportunity cost is the `TOPK` sweep that is worth more.

**Chasing the public leaderboard past the third decimal.** It is a subset. Final rankings come from
the private split. Optimise your held-out validation and trust it.

**Rewriting blocking from scratch** because a clever idea arrives at hour 18. Tune the parameters of
the thing that already works and is already measured.

**Clustering S1 entities together.** The task is one-directional: each S1 entity gets a set of S2/S3
IDs. Transitive closure across S1 entities is not asked for and actively hurts precision.

---

## 9. If something breaks

**Out of memory** — lower `MAX_TARGETS`, then `N_TRAIN_S1`. Process one country at a time; the
notebook already does, and the per-country packs can be written to disk and reloaded.

**Blocking recall is low for one country** — check whether that country's names are in a non-Latin
script and whether transliteration is firing. Character 3-grams on the transliterated form are the
fallback that should catch it.

**Validation score much higher than leaderboard** — most likely a leak from splitting by pair instead
of by entity. The notebook splits by entity via `split_entities`; verify no later edit broke that.

**Predictions mostly empty** — probabilities are miscalibrated low. Check the calibration table the
notebook prints, and enable the isotonic calibrator.

---

## 10. Honest assessment

The pipeline is sound and the structural findings are verified rather than assumed, which is the part
that usually separates a working entity-resolution system from one that scores well offline and
disappoints. The two things I would most want more time for are **blocking recall above 97%**, which
is where the remaining 4.5 points live, and a **larger, harder validation arena** to settle the
decision-rule question properly rather than on a 12k-entity proxy.

What I would not change under time pressure: the country partition, the conflict-resolution step, and
training the classifier on blocking's own output. Those three are cheap, measured, and load-bearing.
