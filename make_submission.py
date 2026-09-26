#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Assemble the submission zip in the layout the brief requires, and refuse to build a
broken one.

    python make_submission.py --output-dir /path/to/output

Expects, relative to this script:
    code/business_entity_resolution/{run.py,README.md,requirements.txt,src/}
    Documentation_template.md
and takes the two TSVs from --output-dir (default ./output).

Writes submission.zip with:
    output/matching_results.tsv
    output/candidate_pairs.tsv
    code/business_entity_resolution/...
    Documentation_template.md
"""
import argparse, os, sys, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REQUIRED_TSV = ["matching_results.tsv", "candidate_pairs.tsv"]


def check_tsv(path):
    """Cheap structural check. The pipeline already runs the official validator; this only
    catches the case where a stale or truncated file is about to be zipped up."""
    problems, n = [], 0
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        if len(header) != 2 or header[0] != "source1_entity_id":
            problems.append(f"unexpected header: {header}")
        seen = set()
        for ln, line in enumerate(f, 2):
            n += 1
            s1, _, rest = line.rstrip("\n").partition("\t")
            if s1 in seen:
                problems.append(f"line {ln}: duplicate source1_entity_id {s1}")
            seen.add(s1)
            bad = [x for x in rest.split(",") if x and not x.startswith(("S2-", "S3-"))]
            if bad:
                problems.append(f"line {ln}: ids that are not S2-/S3-: {bad[:3]}")
            if len(problems) > 10:
                break
    return n, problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", default=os.path.join(HERE, "output"),
                    help="directory holding matching_results.tsv and candidate_pairs.tsv")
    ap.add_argument("--docs", default=os.path.join(HERE, "Documentation_template.md"))
    ap.add_argument("--code", default=os.path.join(HERE, "code"))
    ap.add_argument("--zip", default=os.path.join(HERE, "submission.zip"))
    ap.add_argument("--force", action="store_true",
                    help="build the zip even if the checks below complain")
    a = ap.parse_args()

    problems, members, rowcounts = [], [], {}

    for name in REQUIRED_TSV:
        p = os.path.join(a.output_dir, name)
        if not os.path.exists(p):
            problems.append(f"missing {p}")
            continue
        n, probs = check_tsv(p)
        problems += probs
        rowcounts[name] = n
        print(f"  output/{name:24s} {n:>9,} rows  {os.path.getsize(p)/1e6:8.1f} MB")
        members.append((p, f"output/{name}"))

    if len(rowcounts) == 2 and len(set(rowcounts.values())) != 1:
        problems.append("row counts disagree between the two files: "
                        + ", ".join(f"{k}={v:,}" for k, v in rowcounts.items()))

    pkg = os.path.join(a.code, "business_entity_resolution")
    for rel in ["run.py", "README.md", "requirements.txt", "src/pipeline.py"]:
        if not os.path.exists(os.path.join(pkg, rel)):
            problems.append(f"missing {os.path.join(pkg, rel)}")
    for root, _dirs, files in os.walk(pkg):
        if "__pycache__" in root:
            continue
        for fn in sorted(files):
            if fn.endswith((".pyc", ".DS_Store")):
                continue
            p = os.path.join(root, fn)
            arc = "code/" + os.path.relpath(p, a.code).replace(os.sep, "/")
            members.append((p, arc))

    if os.path.exists(a.docs):
        txt = open(a.docs, encoding="utf-8").read()
        if "[FULL RUN]" in txt:
            problems.append(f"{os.path.basename(a.docs)} still has [FULL RUN] placeholders - "
                            f"paste in the numbers from the full run")
        if "[your team name]" in txt:
            problems.append(f"{os.path.basename(a.docs)} still has the team-name placeholder")
        members.append((a.docs, "Documentation_template.md"))
    else:
        problems.append(f"missing {a.docs}")

    if problems:
        print("\nproblems:")
        for p in problems:
            print("  -", p)
        if not a.force:
            print("\nnot building the zip. Fix the above, or pass --force if you disagree.")
            return 1
        print("\n--force given, building anyway.")

    with zipfile.ZipFile(a.zip, "w", zipfile.ZIP_DEFLATED) as z:
        for src, arc in members:
            z.write(src, arc)
    print(f"\nwrote {a.zip}  ({os.path.getsize(a.zip)/1e6:.1f} MB, {len(members)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
