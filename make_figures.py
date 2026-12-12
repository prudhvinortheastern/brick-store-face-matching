#!/usr/bin/env python3
"""
Paper / presentation figures for the Brick Store Museum face-matching project.

Run after face_match.py has been run with both models:
  python3 -I make_figures.py

Reads  face_results_arcface/ and face_results_sface/
Writes paper_figures/
  fig1_roc.png               same-person verification ROC, both models
  fig2_score_distribution.png same vs different person score histograms
  fig3_top_matches.png       unidentified face -> best named match (High confidence)
  fig4_same_person_groups.png unidentified photos grouped as the same person
  fig5_sitting_number.png    sitting-number clue confirmed by the face model
  model_comparison.md / .csv side-by-side numbers
"""
import csv
import json
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "paper_figures")
MODELS = [("arcface", "ArcFace (ResNet-50)", "#2563eb"), ("sface", "SFace", "#d97706")]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def rdir(m):
    return os.path.join(HERE, f"face_results_{m}")


def crop(m, fid):
    img = cv2.imread(os.path.join(rdir(m), "crops", f"{fid}.jpg"))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else np.ones((112, 112, 3))


def rows(m, name):
    p = os.path.join(rdir(m), name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def short(s, n=22):
    return s if len(s) <= n else s[: n - 1] + "…"


def fig_roc(avail):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for m, label, color in avail:
        d = np.load(os.path.join(rdir(m), "verification_pairs.npz"))
        y = np.r_[np.ones(len(d["same"])), np.zeros(len(d["diff"]))]
        fpr, tpr, _ = roc_curve(y, np.r_[d["same"], d["diff"]])
        auc = json.load(open(os.path.join(rdir(m), "metrics.json")))["verify_auc"]
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{label}  AUC {auc:.3f}")
    ax.plot([0, 1], [0, 1], ls="--", color="#999", lw=1, label="chance")
    ax.set(xlabel="False-match rate", ylabel="True-match rate",
           title="Is this the same person?\n(pairs of named museum photos)")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.savefig(os.path.join(OUT, "fig1_roc.png"))
    plt.close(fig)


def fig_hist(avail):
    fig, axes = plt.subplots(1, len(avail), figsize=(4.4 * len(avail), 3.2), squeeze=False)
    for ax, (m, label, _) in zip(axes[0], avail):
        d = np.load(os.path.join(rdir(m), "verification_pairs.npz"))
        js = json.load(open(os.path.join(rdir(m), "metrics.json")))
        bins = np.linspace(-0.3, 1, 53)
        ax.hist(d["diff"], bins=bins, density=True, alpha=0.6, color="#9ca3af", label="different people")
        ax.hist(d["same"], bins=bins, density=True, alpha=0.7, color="#16a34a", label="same person")
        ax.axvline(js["pair_thr"], color="#111", ls="--", lw=1)
        ax.text(js["pair_thr"] + 0.02, ax.get_ylim()[1] * 0.55, "1% false-match\nthreshold", fontsize=7)
        ax.set(title=label, xlabel="Cosine similarity", ylabel="Density")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.savefig(os.path.join(OUT, "fig2_score_distribution.png"))
    plt.close(fig)


def fig_matches(m, n=8):
    # skip the album "Jpeg"/"jpg" copy folders: those are rescans of named pages
    cand = [r for r in rows(m, "candidate_matches.csv") if r["match_type"] == "likely same person"
            and not r["folder"].lower().endswith(("/jpeg", "/jpg"))]
    faces = rows(m, "faces.csv")
    # need the matched face id: recompute from embeddings by best named face of that person
    E = np.load(os.path.join(rdir(m), "embeddings.npy"))
    named = [i for i, f in enumerate(faces) if f["named"] and ";" not in f["named"] and f["face_rank"] == "0"]
    picks = []
    seen_people = set()
    for r in cand:
        if r["match1"] in seen_people:
            continue
        q = int(r["face_id"])
        pool = [i for i in named if r["match1"].lower() in faces[i]["named"].lower()] or named
        best = max(pool, key=lambda i: float(E[q] @ E[i]))
        picks.append((q, best, r))
        seen_people.add(r["match1"])
        if len(picks) == n:
            break
    if not picks:
        return
    fig, axes = plt.subplots(2, len(picks), figsize=(1.55 * len(picks), 3.9))
    axes = np.atleast_2d(axes).reshape(2, -1)
    for j, (q, b, r) in enumerate(picks):
        axes[0, j].imshow(crop(m, q))
        axes[0, j].set_title(short(r["file"], 18), fontsize=6)
        axes[1, j].imshow(crop(m, b))
        axes[1, j].set_title(f"{short(r['match1'], 18)}\n{float(r['score1']):.2f}", fontsize=7)
        for a in (axes[0, j], axes[1, j]):
            a.axis("off")
    axes[0, 0].text(-0.15, 0.5, "Unidentified", transform=axes[0, 0].transAxes, rotation=90,
                    va="center", ha="right", fontsize=8)
    axes[1, 0].text(-0.15, 0.5, "Best named match", transform=axes[1, 0].transAxes, rotation=90,
                    va="center", ha="right", fontsize=8)
    fig.suptitle("High-confidence matches for unidentified portraits", fontsize=10)
    fig.savefig(os.path.join(OUT, "fig3_top_matches.png"))
    plt.close(fig)


def fig_groups(m, n_groups=6, per=6):
    # skip near-copies of one print (avg >= 0.9) so the figure shows different photos
    groups = [g for g in rows(m, "curator_groups.csv")
              if g["kind"].startswith("same person") and float(g["avg_similarity"]) < 0.9]
    members = {}
    for r in rows(m, "same_sitter_clusters.csv"):
        members.setdefault(r["cluster"], []).append(int(r["face_id"]))
    groups = sorted(groups, key=lambda g: -float(g["avg_similarity"]) * min(int(g["photos"]), 4))[:n_groups]
    if not groups:
        return
    fig, axes = plt.subplots(len(groups), per, figsize=(1.4 * per, 1.6 * len(groups)), squeeze=False)
    for i, g in enumerate(groups):
        ids = members.get(g["group"], [])[:per]
        for j in range(per):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(ids):
                ax.imshow(crop(m, ids[j]))
        lab = f"Group {g['group']}\n{g['photos']} photos\nsim {float(g['avg_similarity']):.2f}"
        if g["suggested_name"]:
            lab += f"\n→ {short(g['suggested_name'], 16)}"
        axes[i, 0].text(-0.1, 0.5, lab, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=7)
    fig.suptitle("Unidentified photos grouped as the same person", fontsize=10)
    fig.savefig(os.path.join(OUT, "fig4_same_person_groups.png"))
    plt.close(fig)


def fig_sitting(m, n=6):
    hints = [r for r in rows(m, "sitting_number_hints.csv") if r["faces_agree"] == "True"]
    seen, picks, people = set(), [], set()
    faces = rows(m, "faces.csv")
    for r in hints:
        if r["face_id"] in seen or r["named_person"] in people:
            continue
        people.add(r["named_person"])
        seen.add(r["face_id"])
        nf = next((i for i, f in enumerate(faces) if f["file"] == r["named_photo"] and f["face_rank"] == "0"), None)
        if nf is not None:
            picks.append((int(r["face_id"]), nf, r))
        if len(picks) == n:
            break
    if not picks:
        return
    fig, axes = plt.subplots(2, len(picks), figsize=(1.6 * len(picks), 3.9))
    axes = np.atleast_2d(axes).reshape(2, -1)
    for j, (q, b, r) in enumerate(picks):
        axes[0, j].imshow(crop(m, q))
        axes[0, j].set_title(f"sitting ({r['sitting_no']})", fontsize=7)
        axes[1, j].imshow(crop(m, b))
        axes[1, j].set_title(f"{short(r['named_person'], 18)}\n{float(r['face_similarity']):.2f}", fontsize=7)
        axes[0, j].axis("off")
        axes[1, j].axis("off")
    fig.suptitle("Shared sitting number, and the face model agrees", fontsize=10)
    fig.savefig(os.path.join(OUT, "fig5_sitting_number.png"))
    plt.close(fig)


def comparison(avail):
    keys = [("faces", "Faces detected", "{:.0f}"),
            ("gallery_people", "Named people in gallery", "{:.0f}"),
            ("verify_auc", "Verification ROC AUC", "{:.3f}"),
            ("verify_eer", "Equal error rate", "{:.1%}"),
            ("verify_tar_at_far_0.01", "True-match rate @ 1% false-match", "{:.1%}"),
            ("top1", "Top-1 identification (leave-one-out)", "{:.1%}"),
            ("match_thr", "Calibrated gallery threshold", "{:.3f}"),
            ("family_auc", "Relatives vs strangers AUC", "{:.3f}"),
            ("likely_matches", "High-confidence new matches", "{:.0f}"),
            ("possible_matches", "Medium-confidence matches", "{:.0f}"),
            ("duplicate_scans", "Duplicate scans (name recovered)", "{:.0f}"),
            ("groups_same_person", "Same-person groups (different photos)", "{:.0f}"),
            ("groups_with_name", "Groups with a suggested name", "{:.0f}"),
            ("sitting_reliability", "Sitting number = same person", "{:.0%}"),
            ("sitting_hints_face_agree", "Sitting hints confirmed by face", "{:.0f}")]
    js = {m: json.load(open(os.path.join(rdir(m), "metrics.json"))) for m, _, _ in avail}
    with open(os.path.join(OUT, "model_comparison.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric"] + [lab for _, lab, _ in avail])
        for k, lab, fmt in keys:
            w.writerow([lab] + [fmt.format(js[m][k]) if js[m].get(k) is not None else "" for m, _, _ in avail])
    with open(os.path.join(OUT, "model_comparison.md"), "w") as fh:
        fh.write("| Metric | " + " | ".join(lab for _, lab, _ in avail) + " |\n")
        fh.write("|---|" + "---|" * len(avail) + "\n")
        for k, lab, fmt in keys:
            fh.write(f"| {lab} | " + " | ".join(
                fmt.format(js[m][k]) if js[m].get(k) is not None else "" for m, _, _ in avail) + " |\n")
    print(open(os.path.join(OUT, "model_comparison.md")).read())


def main():
    os.makedirs(OUT, exist_ok=True)
    avail = [x for x in MODELS if os.path.exists(os.path.join(rdir(x[0]), "metrics.json"))]
    if not avail:
        raise SystemExit("run face_match.py first")
    best = avail[0][0]
    fig_roc(avail)
    fig_hist(avail)
    fig_matches(best)
    fig_groups(best)
    fig_sitting(best)
    comparison(avail)
    print("figures in", OUT)


if __name__ == "__main__":
    main()
