#!/usr/bin/env python3
"""
Brick Store Museum - face matching (computer vision step).

Face detector: OpenCV YuNet. Face recognizer (pretrained, pick with --model):
  sface    OpenCV SFace, 128-d embeddings (light, fast)
  arcface  InsightFace ArcFace ResNet-50 (buffalo_l w600k_r50), 512-d embeddings

What it does
  1. Finds every face in every photo (duplicate image files are skipped).
  2. Builds a labelled GALLERY from identified photos (labels come from
     people.csv, produced by family_relations.py).
  3. Measures how well faces match on this archive:
       - same-person identification accuracy (leave-one-out)
       - whether relatives look more alike than strangers (family AUC)
  4. For every UNLABELLED face, suggests the closest identified people.
  5. Groups unlabelled faces that look like the same sitter.
  6. Uses the photographer's sitting numbers, e.g. "(20)" in
     "1978.M.i.475 (20) Helen Cross", as a second, independent clue.
  7. Writes CSVs plus review.html with face crops side by side.

Usage
  python3 -I family_relations.py "<museum folder>"        # makes people.csv
  python3 -I face_match.py "<museum folder>" --model arcface
  python3 -I face_match.py "<museum folder>" --model sface

Outputs (default ./face_results_<model>)
  curator_ranked_matches.csv    FOR THE CURATOR: each unidentified face -> top-5
                                named people, with a High/Medium/Low confidence
  curator_groups.csv            FOR THE CURATOR: unidentified photos that seem to
                                show the same person, with a suggested name
  faces.csv, embeddings.npy     every detected face + its embedding
  candidate_matches.csv         same as ranked list, top-3, with face ids
  same_sitter_clusters.csv      one row per face in each group
  sitting_number_hints.csv      unlabelled photo shares a sitting no. with a named one
  verification_pairs.npz        same/different-person pair scores (for ROC plots)
  metrics.md, metrics.json      accuracy numbers
  review.html + crops/          visual review page
"""
import argparse
import csv
import hashlib
import html
import json
import os
import re
import sys
from collections import defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DET_MODEL = os.path.join(HERE, "models", "face_detection_yunet_2023mar.onnx")
REC_MODEL = os.path.join(HERE, "models", "face_recognition_sface_2021dec.onnx")
ARC_MODEL = os.path.join(HERE, "models", "w600k_r50.onnx")
IMAGE_EXT = {".jpg", ".jpeg", ".tif", ".tiff", ".png", ".bmp"}

DET_SCORE = 0.75        # detector confidence threshold
MIN_FACE = 40           # px, ignore tiny faces (crowds, background)
MAX_SIDE = 1600         # downscale large scans before detection
SAME_PERSON = 0.363     # OpenCV's published SFace cosine threshold (modern photos)
PAIR_FAR = 0.01         # pairwise "same person" threshold: 1% false-accept rate
DUP_SIM = 0.93          # near-identical: another scan/copy of the same print

# ArcFace 112x112 alignment template (eyes, nose, mouth corners).
# YuNet returns landmarks in the same order (image-left eye first).
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


class Embedder:
    """Wraps the two pretrained recognizers behind one interface."""

    def __init__(self, model):
        self.model = model
        if model == "sface":
            self.sf = cv2.FaceRecognizerSF.create(REC_MODEL, "")
        elif model == "arcface":
            if not os.path.exists(ARC_MODEL):
                sys.exit(f"{ARC_MODEL} missing: extract w600k_r50.onnx from InsightFace "
                         "buffalo_l.zip (github.com/deepinsight/insightface releases v0.7)")
            self.net = cv2.dnn.readNetFromONNX(ARC_MODEL)
        else:
            sys.exit(f"unknown model {model}")

    def align(self, img, det):
        if self.model == "sface":
            return self.sf.alignCrop(img, det)
        src = np.array(det[4:14], dtype=np.float32).reshape(5, 2)
        M, _ = cv2.estimateAffinePartial2D(src, ARCFACE_DST, method=cv2.LMEDS)
        return cv2.warpAffine(img, M, (112, 112), borderValue=0)

    def embed(self, aligned):
        if self.model == "sface":
            v = self.sf.feature(aligned).flatten()
        else:
            blob = cv2.dnn.blobFromImage(aligned, 1 / 127.5, (112, 112),
                                         (127.5, 127.5, 127.5), swapRB=True)
            self.net.setInput(blob)
            v = self.net.forward().flatten()
        return v / (np.linalg.norm(v) + 1e-9)


def verification_stats(same, diff):
    """ROC AUC, equal error rate and TAR at fixed false-accept rates."""
    from sklearn.metrics import roc_auc_score, roc_curve
    y = np.r_[np.ones(len(same)), np.zeros(len(diff))]
    s = np.r_[same, diff]
    fpr, tpr, thr = roc_curve(y, s)
    eer_i = int(np.argmin(np.abs(fpr - (1 - tpr))))
    out = {"auc": float(roc_auc_score(y, s)), "eer": float((fpr[eer_i] + 1 - tpr[eer_i]) / 2)}
    for far in (0.01, 0.001):
        i = max(int(np.searchsorted(fpr, far, side="right")) - 1, 0)
        out[f"tar_at_far_{far}"] = float(tpr[i])
        out[f"thr_at_far_{far}"] = float(thr[i])
    return out


def surname_key(name):
    k = re.sub(r"[^a-z]", "", name.lower())
    k = re.sub(r"(.)\1", r"\1", k)
    return re.sub(r"ck$", "c", k)


def person_key(name):
    return re.sub(r"[^a-z ]", "", name.lower()).strip()


def surname_only(name):
    return len(person_key(name).split()) < 2


def same_name(a, b):
    """Spelling variants of one person: Lillan/Lillie/Lillian Moody,
    Grace/Gracie Thompson, Sarah Shepley Parsons / Sarah Johnson Shepley Parsons."""
    from difflib import SequenceMatcher
    ta, tb = person_key(a).split(), person_key(b).split()
    if len(ta) < 2 or len(tb) < 2 or surname_key(ta[-1]) != surname_key(tb[-1]):
        return False
    if set(ta) <= set(tb) or set(tb) <= set(ta):
        return True
    a0, b0 = sorted([ta[0], tb[0]], key=len)
    if len(a0) >= 3 and b0.startswith(a0):        # Nat / Nathaniel
        return True
    return SequenceMatcher(None, ta[0], tb[0]).ratio() >= 0.75 and \
        (len(ta) == 2 or len(tb) == 2 or ta[1][0] == tb[1][0])


def merge_names(names):
    """Map each name to a canonical person id (union-find over same_name)."""
    uniq = sorted(set(names), key=len, reverse=True)
    parent = {n: n for n in uniq}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, a in enumerate(uniq):
        for b in uniq[i + 1:]:
            if same_name(a, b):
                parent[find(b)] = find(a)
    return {n: find(n) for n in uniq}


def sitting_numbers(filename):
    """Albion Moody studio numbers, e.g. '(20)' in '1978.M.i.475 (20) Helen Cross'.
    Only for 1978.M.* files: elsewhere '(12)' is just an album page index."""
    if not re.match(r"^\d{4}\.M\.", filename):
        return []
    return re.findall(r"\((\d{1,5})\)", filename)


def sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:                          # some TIFFs: fall back to PIL
        try:
            from PIL import Image
            with Image.open(path) as im:
                img = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception:
            return None
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    h, w = img.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def confidence(score, match_thr, pair_thr):
    """High: passes the open-set gallery threshold (5% false match).
    Medium: passes the pairwise 1%-false-match threshold. Low: below both."""
    if score >= match_thr:
        return "High"
    if score >= pair_thr:
        return "Medium"
    return "Low"


def load_labels(people_csv):
    """(folder, file) -> list of {name, surname}; plus album per photo."""
    labels = defaultdict(list)
    with open(people_csv, newline="") as fh:
        for r in csv.DictReader(fh):
            labels[(r["folder"], r["file"])].append(
                {"name": r["person"], "surname": r["surname"]})
    return labels


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="the Brick Store Museum folder")
    ap.add_argument("--model", choices=["arcface", "sface"], default="arcface")
    ap.add_argument("--out", help="output folder (default face_results_<model>)")
    args = ap.parse_args()
    root = args.root
    out = args.out or os.path.join(HERE, f"face_results_{args.model}")
    model_name = {"arcface": "ArcFace (ResNet-50)", "sface": "SFace"}[args.model]
    crops_dir = os.path.join(out, "crops")
    os.makedirs(crops_dir, exist_ok=True)
    people_csv = os.path.join(HERE, "people.csv")
    if not os.path.exists(people_csv):
        sys.exit("people.csv not found - run family_relations.py first")
    labels = load_labels(people_csv)

    detector = cv2.FaceDetectorYN.create(DET_MODEL, "", (320, 320), DET_SCORE, 0.3, 5000)
    recognizer = Embedder(args.model)

    # ---------------------------------------------------------- 1. detect + embed
    files = []
    for dp, _, fs in os.walk(root):
        for f in sorted(fs):
            if os.path.splitext(f)[1].lower() in IMAGE_EXT:
                files.append((os.path.relpath(dp, root), f))
    print(f"{len(files)} image files")

    faces, embs, seen = [], [], {}
    n_dupe = n_fail = 0
    for i, (folder, f) in enumerate(files):
        path = os.path.join(root, folder, f)
        digest = sha1(path)
        if digest in seen:
            n_dupe += 1
            continue
        seen[digest] = (folder, f)
        img = load_image(path)
        if img is None:
            n_fail += 1
            continue
        h, w = img.shape[:2]
        detector.setInputSize((w, h))
        _, dets = detector.detect(img)
        if dets is None:
            dets = []
        album = folder.split(os.sep)[1] if folder.startswith("Named Family Albums" + os.sep) else ""
        named = labels.get((folder, f), [])
        kept = [d for d in dets if min(d[2], d[3]) >= MIN_FACE]
        kept.sort(key=lambda d: -d[2] * d[3])      # largest first
        for j, d in enumerate(kept):
            aligned = recognizer.align(img, d)
            feat = recognizer.embed(aligned)
            fid = len(faces)
            cv2.imwrite(os.path.join(crops_dir, f"{fid}.jpg"), aligned)
            faces.append({
                "face_id": fid, "folder": folder, "file": f, "album": album,
                "face_rank": j, "n_faces": len(kept),
                "x": int(d[0]), "y": int(d[1]), "w": int(d[2]), "h": int(d[3]),
                "score": round(float(d[14]), 3),
                "named": "; ".join(p["name"] for p in named),
                "sitting": " ".join(sitting_numbers(f)),
            })
            embs.append(feat)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(files)} files, {len(faces)} faces")
    E = np.array(embs, dtype=np.float32)
    print(f"{len(faces)} faces from {len(seen) - n_fail} unique images "
          f"({n_dupe} duplicate files skipped, {n_fail} unreadable)")

    # ---------------------------------------------------------- 2. gallery
    # identity label only when the photo names exactly ONE person and we use
    # its largest face; multi-person photos can't be assigned face-by-face.
    gallery = []          # (face_idx, person_name, surname)
    for k, fc in enumerate(faces):
        named = labels.get((fc["folder"], fc["file"]), [])
        if len(named) == 1 and fc["face_rank"] == 0 and named[0]["surname"]:
            gallery.append((k, named[0]["name"], named[0]["surname"]))
    gal_idx = np.array([g[0] for g in gallery], dtype=int)
    canon = merge_names([person_key(g[1]) for g in gallery])
    gal_person = [canon[person_key(g[1])] for g in gallery]
    gal_known = [not surname_only(g[1]) for g in gallery]   # first name known
    gal_display = [g[1] for g in gallery]
    gal_family = [surname_key(g[2]) for g in gallery]
    G = E[gal_idx] if len(gal_idx) else np.zeros((0, E.shape[1]), np.float32)
    gal_files = [faces[k]["file"] for k in gal_idx]
    labelled_face = set(int(k) for k in gal_idx)
    named_photo = {(fc["folder"], fc["file"]) for fc in faces if fc["named"]}

    metrics = [f"# Face matching metrics - {model_name}\n",
               f"- Faces detected: {len(faces)}",
               f"- Labelled gallery faces (one named person per photo): {len(gallery)} "
               f"covering {len(set(gal_person))} people and {len(set(gal_family))} families\n"]

    # ---------------------------------------------------------- 3a. same-person accuracy
    S = G @ G.T if len(G) else np.zeros((0, 0))
    counts = defaultdict(int)
    for p in gal_person:
        counts[p] += 1
    correct = total = 0
    same_sims, diff_sims = [], []
    impostor_top, genuine_top = [], []     # for threshold calibration
    for a in range(len(G)):
        for b in range(a + 1, len(G)):
            if gal_files[a] == gal_files[b] or not (gal_known[a] and gal_known[b]):
                continue
            (same_sims if gal_person[a] == gal_person[b] else diff_sims).append(S[a, b])
        row = S[a].copy()
        row[a] = -2
        for b in range(len(G)):        # surname-only labels may be this person
            if not gal_known[b] and gal_family[b] == gal_family[a]:
                row[b] = -2
        best = int(np.argmax(row))
        if counts[gal_person[a]] < 2:
            if gal_known[a]:
                impostor_top.append(row[best])   # true person absent from gallery
            continue
        total += 1
        ok = gal_person[best] == gal_person[a]
        correct += ok
        genuine_top.append(row[best] if ok else -1.0)
    # Open-set threshold: a face whose real person is NOT in the gallery should
    # rarely score above it (5% false-match rate).
    match_thr = float(np.percentile(impostor_top, 95)) if impostor_top else 0.8
    summary = {"model": args.model, "model_name": model_name, "faces": len(faces),
               "gallery_faces": len(gallery), "gallery_people": len(set(gal_person)),
               "match_thr": match_thr}

    # Verification: "is this the same person?" on pairs of named photos
    ver = verification_stats(same_sims, diff_sims) if same_sims and diff_sims else {}
    pair_thr = ver.get(f"thr_at_far_{PAIR_FAR}", 0.5)
    summary.update({f"verify_{k}": v for k, v in ver.items()},
                   same_pairs=len(same_sims), diff_pairs=len(diff_sims), pair_thr=pair_thr)
    np.savez(os.path.join(out, "verification_pairs.npz"),
             same=np.array(same_sims), diff=np.array(diff_sims))
    if ver:
        metrics.append(
            "## Same-person verification (is this pair the same person?)\n\n"
            f"- Pairs of named photos: {len(same_sims)} same-person, {len(diff_sims)} different\n"
            f"- ROC AUC: {ver['auc']:.3f}   Equal error rate: {100 * ver['eer']:.1f}%\n"
            f"- True-match rate at 1% false-match rate: {100 * ver['tar_at_far_0.01']:.1f}% "
            f"(threshold {ver['thr_at_far_0.01']:.3f})\n"
            f"- True-match rate at 0.1% false-match rate: {100 * ver['tar_at_far_0.001']:.1f}%\n")

    if total:
        recall = float(np.mean(np.array(genuine_top) >= match_thr))
        summary.update(top1=correct / total, top1_queries=total, recall_at_match_thr=recall,
                       impostor_median=float(np.median(impostor_top)))
        metrics.append(f"## Same-person identification (leave-one-out)\n\n"
                       f"- Queries (people with 2+ photos): {total}\n"
                       f"- Top-1 correct: {correct} ({100 * correct / total:.1f}%)\n"
                       f"- Mean similarity, same person: {np.mean(same_sims):.3f} "
                       f"vs different people: {np.mean(diff_sims):.3f}\n"
                       f"- A face whose person is absent from the gallery still scores "
                       f"{np.median(impostor_top):.3f} (median) against its closest wrong person "
                       f"(OpenCV's stock SFace threshold is {SAME_PERSON}).\n"
                       f"- Calibrated match threshold (5% false-match rate): {match_thr:.3f}; "
                       f"at that threshold {100 * recall:.0f}% of true matches are kept\n")

    # ---------------------------------------------------------- 3b. family resemblance
    # one mean embedding per person, then compare pairs of DIFFERENT people
    pers = defaultdict(list)
    pfam = {}
    for v, p, fam, known in zip(G, gal_person, gal_family, gal_known):
        if not known:
            continue                     # "Moody" alone could be anyone
        pers[p].append(v)
        pfam[p] = fam
    names = sorted(pers)
    P = np.array([np.mean(pers[n], axis=0) for n in names]) if names else np.zeros((0, 128))
    if len(P):
        P /= np.linalg.norm(P, axis=1, keepdims=True)
    fam_same, fam_diff = [], []
    fam_pairs = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            s = float(P[a] @ P[b])
            if pfam[names[a]] == pfam[names[b]]:
                fam_same.append(s)
                fam_pairs.append((s, names[a], names[b]))
            else:
                fam_diff.append(s)
    if fam_same and fam_diff:
        try:
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score([1] * len(fam_same) + [0] * len(fam_diff), fam_same + fam_diff)
            auc_txt = f"{auc:.3f}"
            summary.update(family_auc=float(auc), family_same_mean=float(np.mean(fam_same)),
                           family_diff_mean=float(np.mean(fam_diff)))
        except Exception:
            auc_txt = "n/a (sklearn missing)"
        metrics.append(
            "## Do relatives look alike? (same surname, different person)\n\n"
            f"- Relative pairs: {len(fam_same)}, mean similarity {np.mean(fam_same):.3f}\n"
            f"- Unrelated pairs: {len(fam_diff)}, mean similarity {np.mean(fam_diff):.3f}\n"
            f"- AUC (0.5 = no signal, 1.0 = perfect): {auc_txt}\n"
            "\nMost alike relatives:\n")
        for s, a, b in sorted(fam_pairs, reverse=True)[:10]:
            metrics.append(f"- {a} / {b}: {s:.3f}")
        metrics.append("")

    # ---------------------------------------------------------- 4. candidate matches
    unl = [k for k, fc in enumerate(faces)
           if (fc["folder"], fc["file"]) not in named_photo]
    cand_rows = []
    if len(G) and unl:
        U = E[unl]
        SU = U @ G.T
        for qi, k in enumerate(unl):
            # best score per person (a person can have several gallery photos)
            best = {}
            for gi in np.argsort(-SU[qi])[:60]:
                p = gal_person[gi]
                if p not in best:
                    best[p] = (float(SU[qi, gi]), gi)
                if len(best) == 5:
                    break
            top = sorted(best.values(), reverse=True)
            row = {"face_id": k, "folder": faces[k]["folder"], "file": faces[k]["file"],
                   "face_in_photo": faces[k]["face_rank"] + 1, "faces_in_photo": faces[k]["n_faces"],
                   "sitting": faces[k]["sitting"]}
            for r, (s, gi) in enumerate(top, 1):
                row[f"match{r}"] = gal_display[gi]
                row[f"score{r}"] = round(s, 3)
                row[f"match{r}_face"] = int(gal_idx[gi])
                row[f"match{r}_photo"] = gal_files[gi]
                row[f"conf{r}"] = confidence(s, match_thr, pair_thr)
            row["likely_same_person"] = top[0][0] >= match_thr if top else False
            s1 = top[0][0] if top else 0
            row["match_type"] = ("duplicate scan of a named photo" if s1 >= DUP_SIM else
                                 "likely same person" if s1 >= match_thr else
                                 "possible" if s1 >= pair_thr else "weak")
            cand_rows.append(row)
    cand_rows.sort(key=lambda r: -r.get("score1", 0))

    # ---------------------------------------------------------- 5. same-sitter clusters
    clusters = []
    if len(unl) > 1:
        from sklearn.cluster import AgglomerativeClustering
        U = E[unl]
        # average linkage at the stricter of the two calibrated thresholds, so a
        # group's members agree as strongly as a High-confidence gallery match
        group_thr = max(pair_thr, match_thr)
        cl = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                     distance_threshold=1 - group_thr).fit(U)
        groups = defaultdict(list)
        for k, c in zip(unl, cl.labels_):
            groups[c].append(k)
        for g in groups.values():
            if len({faces[k]["file"] for k in g}) >= 2:
                clusters.append(g)
        clusters.sort(key=len, reverse=True)
    # most coherent groups first
    clusters.sort(key=lambda g: -float((E[g] @ E[g].T).mean()))
    group_rows = []
    for i, g in enumerate(clusters, 1):
        V = E[g]
        sims = V @ V.T
        cohesion = float((sims.sum() - len(g)) / max(len(g) * (len(g) - 1), 1))
        c = V.mean(axis=0)
        c /= np.linalg.norm(c) + 1e-9
        sug, sug_s = "", 0.0
        if len(G):
            gs = G @ c
            j = int(np.argmax(gs))
            sug_s = float(gs[j])
            if sug_s >= match_thr:
                sug = gal_display[j]
        group_rows.append({
            "group": i, "photos": len({faces[k]["file"] for k in g}), "faces": len(g),
            "avg_similarity": round(cohesion, 3),
            "kind": "copies of one print" if sims.min() >= DUP_SIM else "same person (different photos)",
            "suggested_name": sug, "suggested_score": round(sug_s, 3) if sug else "",
            "files": " | ".join(sorted({faces[k]["folder"] + "/" + faces[k]["file"] for k in g})),
            "face_ids": g})

    # ---------------------------------------------------------- 6. sitting numbers
    by_sitting = defaultdict(list)          # number -> labelled gallery faces
    for gi, k in enumerate(gal_idx):
        for n in faces[k]["sitting"].split():
            by_sitting[n].append(gi)
    sit_rows = []
    for k in unl:
        for n in faces[k]["sitting"].split():
            for gi in by_sitting.get(n, []):
                s = float(E[k] @ G[gi])
                sit_rows.append({"face_id": k, "file": faces[k]["file"], "sitting_no": n,
                                 "named_photo": gal_files[gi], "named_person": gal_display[gi],
                                 "face_similarity": round(s, 3),
                                 "faces_agree": s >= pair_thr,
                                 "named_face": int(gal_idx[gi])})
    sit_rows.sort(key=lambda r: -r["face_similarity"])
    # how reliable are sitting numbers? check pairs of NAMED photos
    s_same = s_diff = 0
    for lst in by_sitting.values():
        for x in range(len(lst)):
            for y in range(x + 1, len(lst)):
                if gal_files[lst[x]] == gal_files[lst[y]]:
                    continue
                if gal_person[lst[x]] == gal_person[lst[y]]:
                    s_same += 1
                else:
                    s_diff += 1
    if s_same + s_diff:
        metrics.append(
            "## Are sitting numbers a reliable clue?\n\n"
            f"- Pairs of named photos sharing a sitting number: {s_same + s_diff}; "
            f"same person in {s_same} ({100 * s_same / (s_same + s_diff):.0f}%)\n"
            "- So a shared sitting number is strong evidence, independent of the face model.\n")

    # ---------------------------------------------------------- 7. write outputs
    np.save(os.path.join(out, "embeddings.npy"), E)

    def write_csv(name, rows, cols):
        with open(os.path.join(out, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    write_csv("faces.csv", faces, list(faces[0].keys()) if faces else ["face_id"])
    write_csv("candidate_matches.csv", cand_rows,
              ["face_id", "folder", "file", "sitting", "match_type", "likely_same_person",
               "match1", "score1", "match2", "score2", "match3", "score3"])
    write_csv("same_sitter_clusters.csv",
              [{"cluster": i, "face_id": k, "folder": faces[k]["folder"], "file": faces[k]["file"]}
               for i, g in enumerate(clusters, 1) for k in g],
              ["cluster", "face_id", "folder", "file"])

    # ---- the two curator deliverables (plain language columns)
    ranked = []
    for r in sorted(cand_rows, key=lambda r: (r["folder"], r["file"], r["face_in_photo"])):
        row = {"photo": r["file"], "folder": r["folder"],
               "face": f'{r["face_in_photo"]} of {r["faces_in_photo"]}',
               "best_guess": r.get("match1", ""), "confidence": r.get("conf1", ""),
               "note": r["match_type"]}
        for i in range(1, 6):
            if f"match{i}" in r:
                row[f"rank{i}"] = f'{r[f"match{i}"]} ({r[f"score{i}"]:.2f}, {r[f"conf{i}"]})'
        ranked.append(row)
    write_csv("curator_ranked_matches.csv", ranked,
              ["photo", "folder", "face", "best_guess", "confidence", "note",
               "rank1", "rank2", "rank3", "rank4", "rank5"])
    write_csv("curator_groups.csv", group_rows,
              ["group", "photos", "faces", "avg_similarity", "kind",
               "suggested_name", "suggested_score", "files"])
    write_csv("sitting_number_hints.csv", sit_rows,
              ["face_id", "file", "sitting_no", "named_person", "named_photo",
               "face_similarity", "faces_agree"])

    strong = sum(1 for r in cand_rows if r["match_type"] == "likely same person")
    dups = sum(1 for r in cand_rows if r["match_type"].startswith("duplicate"))
    possible = sum(1 for r in cand_rows if r["match_type"] == "possible")
    multi = sum(1 for g in group_rows if g["kind"].startswith("same person"))
    named_groups = sum(1 for g in group_rows if g["suggested_name"])
    agree = sum(r["faces_agree"] for r in sit_rows)
    summary.update(unlabelled_faces=len(unl), duplicate_scans=dups, likely_matches=strong,
                   possible_matches=possible, groups=len(group_rows),
                   groups_same_person=multi, groups_with_name=named_groups,
                   sitting_hints=len(sit_rows), sitting_hints_face_agree=int(agree),
                   sitting_reliability=(s_same / (s_same + s_diff)) if s_same + s_diff else None)
    metrics += ["## Unlabelled faces\n",
                f"- Unlabelled faces: {len(unl)}",
                f"- Duplicate scans of a named photo (score >= {DUP_SIM}) - name recovered: {dups}",
                f"- High confidence: likely same person ({match_thr:.3f} <= score < {DUP_SIM}): {strong}",
                f"- Medium confidence: possible match ({pair_thr:.3f} <= score < {match_thr:.3f}): {possible}",
                f"- Groups of unidentified photos showing the same person (avg similarity >= {max(pair_thr, match_thr):.3f}): {len(group_rows)} "
                f"({multi} different photos, {len(group_rows) - multi} copies of one print; "
                f"{named_groups} with a suggested name)",
                f"- Sitting-number hints: {len(sit_rows)} ({agree} where the face also agrees)\n",
                f"Scores are cosine similarity of {model_name} embeddings. They are leads for a "
                "curator to check, not identifications."]
    with open(os.path.join(out, "metrics.md"), "w") as fh:
        fh.write("\n".join(metrics) + "\n")
    with open(os.path.join(out, "metrics.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    write_review(out, faces, cand_rows, group_rows, sit_rows, metrics)
    print("\n".join(metrics))
    print(f"\nResults in {out}")


def write_review(out, faces, cand_rows, group_rows, sit_rows, metrics):
    e = html.escape

    def img(fid, cap=""):
        f = faces[fid]
        return (f'<figure><img src="crops/{fid}.jpg" loading="lazy" '
                f'title="{e(f["folder"] + "/" + f["file"])}"><figcaption>{e(cap)}</figcaption></figure>')

    parts = ["""<!doctype html><meta charset="utf-8"><title>Face Match Review</title>
<style>
:root{--bg:#faf8f5;--fg:#222;--mut:#666;--card:#fff;--line:#ddd;--ok:#1a7f37}
@media (prefers-color-scheme:dark){:root{--bg:#1a1a1a;--fg:#eee;--mut:#aaa;--card:#262626;--line:#3a3a3a;--ok:#4ac26b}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;margin:0 auto;max-width:1100px;padding:16px}
h1{font-size:22px}h2{margin-top:32px;border-bottom:1px solid var(--line);padding-bottom:4px}
.row{display:flex;gap:10px;align-items:flex-start;flex-wrap:wrap;background:var(--card);
border:1px solid var(--line);border-radius:8px;padding:10px;margin:8px 0}
figure{margin:0;width:112px;text-align:center}img{width:112px;height:112px;border-radius:4px;display:block}
figcaption{font-size:11px;color:var(--mut);word-break:break-word}
.meta{font-size:12px;color:var(--mut);flex:1;min-width:200px}.ok{color:var(--ok);font-weight:600}
pre{white-space:pre-wrap;background:var(--card);border:1px solid var(--line);padding:10px;border-radius:8px}
</style><h1>Brick Store Museum: face match review</h1>
<p>Left: unlabelled face. Right: closest identified people. These are suggestions for a curator to check.</p>"""]
    parts.append("<h2>Metrics</h2><pre>" + e("\n".join(metrics)) + "</pre>")

    parts.append("<h2>Sitting-number hints (same photographer number as a named photo)</h2>")
    for r in sit_rows[:80]:
        flag = '<span class="ok">faces agree</span>' if r["faces_agree"] else "faces differ"
        parts.append(f'<div class="row">{img(r["face_id"], r["file"])}'
                     f'{img(r["named_face"], r["named_person"])}'
                     f'<div class="meta">sitting ({e(r["sitting_no"])}) - similarity '
                     f'{r["face_similarity"]} - {flag}</div></div>')

    parts.append("<h2>Top candidate identities for unlabelled faces</h2>")
    for r in cand_rows[:120]:
        figs = "".join(img(r[f"match{i}_face"], f'{r[f"match{i}"]} ({r[f"score{i}"]})')
                       for i in (1, 2, 3, 4, 5) if f"match{i}" in r)
        flag = f'<span class="ok">{e(r["match_type"])}</span>' if r["likely_same_person"] else ""
        parts.append(f'<div class="row">{img(r["face_id"], r["file"])}{figs}'
                     f'<div class="meta">{e(r["folder"])}<br>{flag}</div></div>')

    parts.append("<h2>Unlabelled faces that look like the same sitter</h2>")
    shown = [g for g in group_rows if g["kind"].startswith("same person")][:60]
    for g in shown:
        name = (f'<br><span class="ok">suggested: {e(g["suggested_name"])} '
                f'({g["suggested_score"]})</span>') if g["suggested_name"] else ""
        parts.append(f'<div class="row"><div class="meta">Group {g["group"]}: {g["photos"]} photos, '
                     f'avg similarity {g["avg_similarity"]}{name}</div>'
                     + "".join(img(k, faces[k]["file"]) for k in g["face_ids"][:12]) + "</div>")

    with open(os.path.join(out, "review.html"), "w") as fh:
        fh.write("\n".join(parts))


if __name__ == "__main__":
    main()
