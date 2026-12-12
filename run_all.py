#!/usr/bin/env python3
"""
Run the whole Brick Store Museum pipeline in order (about 10-12 minutes):
  1. family_relations.py         names + family links from filenames
  2. face_match.py --arcface     main model (ranked matches + same-person groups)
  3. face_match.py --sface       baseline model, for the comparison
  4. make_figures.py             paper figures + model comparison table

Usage:  python3 run_all.py ["<museum folder>"]
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.expanduser("~/Downloads/Brick Store Museum__Experiential Project Fall _26")
museum = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
if not os.path.isdir(museum):
    sys.exit(f"Museum folder not found: {museum}")

steps = [
    ("Family relations", ["family_relations.py", museum]),
    ("Face matching - ArcFace", ["face_match.py", museum, "--model", "arcface"]),
    ("Face matching - SFace", ["face_match.py", museum, "--model", "sface"]),
    ("Paper figures", ["make_figures.py"]),
]
for i, (name, cmd) in enumerate(steps, 1):
    print(f"\n=== Step {i}/{len(steps)}: {name} ===", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, "-I", *cmd], cwd=HERE)
    if r.returncode != 0:
        sys.exit(f"Step '{name}' failed (exit {r.returncode})")
    print(f"--- done in {time.time() - t:.0f}s", flush=True)

print("\nAll done. Open these:")
for p in ["face_results_arcface/curator_ranked_matches.csv",
          "face_results_arcface/curator_groups.csv",
          "face_results_arcface/review.html",
          "paper_figures/model_comparison.md"]:
    print("  ", os.path.join(HERE, p))
