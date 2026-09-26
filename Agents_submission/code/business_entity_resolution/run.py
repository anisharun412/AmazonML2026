#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Command-line entry point for the entity-resolution pipeline.

Thin wrapper: it translates flags into the ER_* environment variables the pipeline already
understands, then executes src/pipeline.py top to bottom in its own namespace. All the real
logic lives in the pipeline module, which is generated verbatim from the notebook.
"""
import argparse, os, runpy, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PIPELINE = os.path.join(HERE, "src", "pipeline.py")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Amazon ML Challenge 2026 - Business Entity Resolution",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data-dir", default=os.environ.get("ER_DATA_DIR"),
                    help="the student_resource directory (the one containing dataset/ and utils/)")
    ap.add_argument("--out", default="output",
                    help="directory for matching_results.tsv and candidate_pairs.tsv")
    ap.add_argument("--work", default=None,
                    help="checkpoint directory (defaults to ./work; put it on durable storage "
                         "if the machine can be interrupted)")
    ap.add_argument("--profile", choices=["lowram", "kaggle", "highram"], default=None,
                    help="memory profile; autodetected from /proc/meminfo when omitted")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny end-to-end run that proves the plumbing in ~2 minutes; "
                         "the scores it prints are meaningless")
    ap.add_argument("--topk", type=int, default=None, help="candidates retrieved per S1 entity")
    ap.add_argument("--max-df", type=int, default=None,
                    help="drop tokens appearing in more than this many target records")
    ap.add_argument("--target-shard", type=int, default=None,
                    help="target records held in memory at once; halve this if you run out")
    ap.add_argument("--no-resume", action="store_true",
                    help="ignore existing per-country checkpoints and recompute everything")
    a = ap.parse_args()

    if a.data_dir:
        if not os.path.isdir(os.path.join(a.data_dir, "dataset", "train")):
            ap.error(f"{a.data_dir} does not look like student_resource/ "
                     f"(no dataset/train inside it)")
        os.environ["ER_DATA_DIR"] = os.path.abspath(a.data_dir)

    os.environ["ER_SMOKE"] = "1" if a.smoke else "0"
    if a.no_resume:        os.environ["ER_RESUME"] = "0"
    if a.profile:          os.environ["ER_PROFILE"] = a.profile
    if a.topk:             os.environ["ER_TOPK"] = str(a.topk)
    if a.max_df:           os.environ["ER_MAX_DF"] = str(a.max_df)
    if a.target_shard:     os.environ["ER_TARGET_SHARD"] = str(a.target_shard)

    # The pipeline writes to ./output and ./work relative to the working directory, matching
    # the notebook. Honour --out/--work by running from a directory laid out that way.
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    root = os.path.dirname(out)
    if os.path.basename(out) != "output":
        ap.error("--out must be a directory named 'output' (the submission layout requires it)")
    if a.work:
        os.makedirs(os.path.abspath(a.work), exist_ok=True)
        os.environ["ER_WORK"] = os.path.abspath(a.work)
    os.chdir(root)

    print(f"data : {os.environ.get('ER_DATA_DIR', '(autodetect)')}")
    print(f"out  : {out}")
    print(f"smoke: {a.smoke}\n", flush=True)

    runpy.run_path(PIPELINE, run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
