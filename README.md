# Brick Store Museum: Face Matching

Prudhvi Reddy, Yillin Wang. Experiential Project, Fall 2026.

Finds the families in the museum's photo filenames, then uses pretrained face
recognition (ArcFace and SFace) to suggest names for unidentified portraits
and to group photos that show the same person.

## Files

| File | Purpose |
|---|---|
| `run_all.py` | Runs every step in order (about 10-12 minutes) |
| `family_relations.py` | Step 1: names and family links from filenames → `people.csv` |
| `face_match.py` | Step 2: face detection and matching (`--model arcface` or `--model sface`) |
| `make_figures.py` | Step 3: paper figures and model comparison table |
| `models/` | Pretrained models: YuNet detector, SFace, ArcFace (InsightFace buffalo_l w600k_r50) |
| `requirements.txt` | Python packages |
| `.vscode/` | Run configurations for VS Code |

## Setup (once)

1. Install Python 3.10 or newer, and [Git LFS](https://git-lfs.com) (the ArcFace model
   in `models/` is 169 MB and is stored with Git LFS). After cloning, run
   `git lfs pull` so the `.onnx` model files are downloaded in full.
2. Install the packages from this folder:
   ```bash
   pip install -r requirements.txt
   ```
3. Put the museum photo folder `Brick Store Museum__Experiential Project Fall _26`
   in your Downloads folder, or pass its location to the script (below).

## Run in VS Code

1. **File → Open Folder…** and choose this folder.
2. Install the **Python** extension if VS Code asks.
3. Open **Run and Debug** (`Cmd+Shift+D` / `Ctrl+Shift+D`).
4. Choose **0. Run everything (all steps in order)** and press ▶.

If you see "No module named cv2", pick the Python you installed the packages
into: `Cmd+Shift+P` → **Python: Select Interpreter**.

## Run from a terminal

```bash
python3 run_all.py
```

If the museum folder is not in Downloads:

```bash
python3 run_all.py "/full/path/to/Brick Store Museum__Experiential Project Fall _26"
```

## Results

| Output | What it is |
|---|---|
| `face_results_arcface/curator_ranked_matches.csv` | Top-5 named matches per unidentified face, with High/Medium/Low confidence |
| `face_results_arcface/curator_groups.csv` | Unidentified photos grouped as the same person |
| `face_results_arcface/review.html` | Visual review page: open in a browser |
| `paper_figures/` | ROC, score distributions, example matches, groups, comparison table |
| `families.csv`, `links.csv`, `summary.md` | Families and the links between them |

Scores are leads for a curator to check, not identifications.

The ArcFace model is from InsightFace and is licensed for non-commercial
research use only.
