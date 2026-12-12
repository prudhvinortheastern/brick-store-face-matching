#!/usr/bin/env python3
"""
Brick Store Museum - family relationship extractor.

Reads the photo FILENAMES in the museum folder (the only place names are
recorded), pulls out people, and works out:
  * which people share a surname (same family)
  * cross-family links: maiden + married names in one person
    ("Sarah Cleaves Lord Barry Perkins"), "Mrs. X (Jane Y)", people pictured
    together, and the surnames grouped in one album folder
  * relationship hints written in the label (Mrs., daughter, aunt, uncle ...)

Usage:
  python3 -I family_relations.py "<path to Brick Store Museum folder>" [out_dir]

Outputs (in out_dir, default = this script's folder):
  people.csv     one row per person per photo
  families.csv   one row per surname with everyone in that family
  links.csv      surname <-> surname connections with the evidence
  summary.md     readable report
"""
import csv
import os
import re
import sys
from collections import defaultdict
from itertools import combinations

IMAGE_EXT = {".jpg", ".jpeg", ".tif", ".tiff", ".png", ".bmp"}

TITLES = {"mr", "mrs", "miss", "ms", "dr", "rev", "capt", "captain", "judge",
          "mr.", "mrs.", "dr.", "rev.", "capt."}
SUFFIXES = {"jr", "sr", "2nd", "3rd", "ii", "iii", "jr.", "sr."}
KIN_WORDS = {"aunt": "aunt", "auntie": "aunt", "uncle": "uncle",
             "cousin": "cousin", "grampa": "grandfather",
             "grandpa": "grandfather", "grandma": "grandmother",
             "mother": "mother", "daughter": "daughter", "son": "son",
             "baby": "with baby", "wife": "wife", "sister": "sister",
             "brother": "brother", "husband": "husband"}
# Labels with these words are group/place photos, not family identifications.
GROUP_WORDS = {"school", "class", "classroom", "team", "firemen", "fire",
               "department", "church", "club", "orchestra", "employees",
               "wrkrs", "workers", "crew", "selectmen", "seletmen", "station",
               "grammar", "students", "hotel", "unitarian", "parish",
               "schoolhouse", "contortionist", "swedish"}
NOISE_WORDS = {"unknown", "unidentified", "maybe", "possibly", "or", "the",
               "people", "file", "grp", "group", "family", "families", "at",
               "house", "s", "from", "book", "row", "back", "front",
               "wedding", "photo", "photograph", "navy", "uniform", "of",
               "person", "hidden", "behind", "child", "old", "a", "b", "e.e.",
               "and", "with", "in", "on", "c", "x", "lot", "early",
               "woman", "women", "man", "men", "ladies", "lady", "young", "two", "three", "one",
               "white", "hair", "yard", "step", "steps", "stoop", "cp", "posing",
               "holding", "up", "chicken", "twins", "brothers", "sea", "shore",
               "kennebunk", "kbunk", "kport", "kennebunkport", "h", "g", "files",
               "hydrangeas", "portrait", "portraits", "possibly",
               # objects / occupations / notes that are not names
               "dog", "cat", "boots", "bikes", "boxers", "fighters", "fireman",
               "poor", "railroad", "rocker", "salesman", "same", "as", "see",
               "watermelon", "wheeled", "cart", "work", "worker", "workman",
               "mousam"}
# Very common 19th-c. first names, used to split run-on labels like
# "Ida Thompson Louise Morton Minnie Thompson" and to avoid treating
# first names as surnames.
FIRST_NAMES = set("""
abby ada addie albion alexander alice allison annie anna ann bertelle bessie
caroline carrie cally charles christian cynthia daniel edith edward eleanor
elizabeth ella ellen elsa elsie elva emma ernest ethel florence francis frank
franklin freddie fred george gertrude grace gracie hannah harold harriet harry
hartley hattie helen henry hilda honor horace horatio hugh ida ira ivory jane
janet john joseph josephine julia kate lillian lillan lillie lil lisbeth lizzie
louie louisa louise lucy lucretia lydia mabel maggie margaret mary melvina
minnie nancy nat nathaniel nellie olive orren owen pamela ralph rebecca rena
robert rob rodney ruth sadie sally sarah seth sidney silas stella stillman theresa almira
sue susan susie sydney sylvia walter will william wm geo chas annie elizabeth
""".split())
TYPOS = {"geroge": "george", "seletmen": "selectmen"}


def surname_key(name):
    """Normalise spelling variants: Gilpatric/Gilpatrick, Hacket/Hackett."""
    k = re.sub(r"[^a-z]", "", name.lower())
    k = re.sub(r"(.)\1", r"\1", k)       # collapse double letters
    k = re.sub(r"ck$", "c", k)            # Gilpatrick -> Gilpatric
    return k


def clean_label(filename):
    s = os.path.splitext(filename)[0]
    s = re.sub(r"\(\d+x\d+\)", " ", s)              # (1024x683)
    s = re.sub(r"\(\s*\(?\d[\d\-]*\)", " ", s)        # (49) (1819-1851)
    s = s.replace("People_File_", " ").replace("_s ", "'s ").replace("_", " ")
    s = re.sub(r"^\s*\d+\s+[A-Za-z]\b(?=\s+[A-Z])", " ", s)   # "1582 A Capt"
    s = re.sub(r"\b(?:KFL|IL)\b", " ", s)
    # drop any token containing a digit (accession numbers, years, c.1890)
    s = " ".join(t for t in s.split() if not re.search(r"\d", t))
    for bad, good in TYPOS.items():
        s = re.sub(bad, good, s, flags=re.I)
    s = re.sub(r"\s+-\s*|\s*-\s+", " (", s) if " -" in s else s  # "Lord -Olive"
    if s.islower():
        s = s.title()                 # "lizzie bourne" -> "Lizzie Bourne"
    return re.sub(r"\s+", " ", s).strip(" ,.-")


def is_group_photo(label):
    words = {w.lower().strip(".,'") for w in label.split()}
    return bool(words & GROUP_WORDS)


def name_tokens(text):
    return [re.sub(r"'s$", "", t.strip(",.")) for t in text.split() if t.strip(",.")]


def is_name_word(t):
    tl = t.lower().strip(".")
    if "." in t.rstrip(".") or (len(tl) <= 2):
        return False          # initials like E.E., A, M
    return (t[:1].isupper() and tl not in NOISE_WORDS and tl not in KIN_WORDS
            and tl not in TITLES and tl not in SUFFIXES)


def parse_label(label, known_surnames):
    """Return list of dicts: {name, surname, hints[]} for one photo label."""
    hints_global = []
    low = label.lower()
    for w, meaning in KIN_WORDS.items():
        if re.search(rf"\b{w}\b", low):
            hints_global.append(meaning)
    if re.search(r"\bdaughter of\b", low):
        m = re.search(r"daughter of ([A-Z][\w.]*(?: [A-Z][\w.]*)*)", label)
        if m:
            hints_global.append(f"daughter of {m.group(1)}")

    # "Mrs. Nathaniel Thompson (Jane Stone Lord)" / "Olive Lord (Mrs. Edward Morton)"
    married_to = None
    paren = re.search(r"\(([^)]*)\)?", label)
    outside = re.sub(r"\([^)]*\)?", " ", label).strip()
    people_text = [outside]
    if paren and paren.group(1).strip():
        inner = paren.group(1).strip()
        if re.match(r"mrs\.?\s", outside, re.I):
            people_text = [inner]
            married_to = re.sub(r"^mrs\.?\s+", "", outside, flags=re.I)
        elif re.match(r"mrs\.?\s", inner, re.I):
            people_text = [outside]
            married_to = re.sub(r"^mrs\.?\s+", "", inner, flags=re.I)
        else:
            people_text = [outside, inner]

    # "Ross, Frank, Dr" -> "Dr Frank Ross"
    m = re.match(r"^([A-Z][a-z]+),\s+(.+)$", people_text[0])
    if m and " " not in m.group(1) and "," in label and len(people_text) == 1:
        rest = [p.strip() for p in m.group(2).split(",")]
        people_text = [" ".join(reversed(rest)) + " " + m.group(1)]

    parts = []
    for txt in people_text:
        parts += [p for p in re.split(r"\s*(?:,|&|\band\b|\bwith\b)\s*", txt) if p]

    people = []
    for part in parts:
        toks = [t for t in name_tokens(part) if is_name_word(t)]
        if not toks:
            continue
        # split run-ons: "Ida Thompson Louise Morton Minnie Thompson"
        chunks, cur = [], []
        for i, t in enumerate(toks):
            cur.append(t)
            nxt = toks[i + 1] if i + 1 < len(toks) else None
            if (nxt and surname_key(t) in known_surnames
                    and t.lower() not in FIRST_NAMES
                    and nxt.lower() in FIRST_NAMES and len(toks) > 3):
                chunks.append(cur)
                cur = []
        if cur:
            chunks.append(cur)
        # "Will Annie Mary Hackett" -> three Hacketts
        expanded = []
        for c in chunks:
            if len(c) >= 3 and all(x.lower() in FIRST_NAMES for x in c[:-1]) \
                    and c[-1].lower() not in FIRST_NAMES and len(chunks) == 1 \
                    and not re.search(r"\b[A-Z]\.", part) and len(c) > 3:
                expanded += [[x, c[-1]] for x in c[:-1]]
            else:
                expanded.append(c)
        people += expanded

    # "Joseph and Mary Titcomb": lone first name inherits the next surname
    out = []
    for i, toks in enumerate(people):
        if len(toks) == 1 and toks[0].lower() in FIRST_NAMES:
            later = next((p for p in people[i + 1:] if len(p) > 1), None)
            if later:
                toks = toks + [later[-1]]
        out.append(toks)

    result = []
    for toks in out:
        sur = toks[-1]
        if sur.lower() in FIRST_NAMES and len(toks) == 1:
            sur = ""            # first name only, e.g. "Lucy"
        hints = list(hints_global)
        if married_to:
            hints.append(f"wife of {married_to}")
        if re.match(r"^\s*mrs\.?\s", label, re.I) and not married_to:
            hints.append("listed under husband's name (Mrs.)")
        # other surnames embedded in the name = maiden / earlier married names
        other = [t for t in toks[:-1] if surname_key(t) in known_surnames
                 and t.lower() not in FIRST_NAMES and len(t) > 2
                 and surname_key(t) != surname_key(sur)]
        result.append({"name": " ".join(toks), "surname": sur,
                       "other_surnames": other, "hints": hints})
    return result


def collect(root):
    rows = []
    for dirpath, _, files in os.walk(root):
        rel = os.path.relpath(dirpath, root)
        album = None
        parts = rel.split(os.sep)
        if parts[0] == "Named Family Albums" and len(parts) > 1:
            album = parts[1]
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() not in IMAGE_EXT:
                continue
            rows.append({"folder": rel, "file": f, "album": album,
                         "label": clean_label(f)})
    return rows


def album_surnames(album):
    name = re.sub(r"\b(Family|Collection|Album)\b|\d+", " ", album)
    return [w for w in re.split(r"\s+", name) if w and w[0].isupper()]


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    root = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out_dir, exist_ok=True)

    rows = collect(root)
    named = [r for r in rows if r["label"] and not re.fullmatch(
        r"(image|unknown|coleman deering album|dudley family album|bourne family album|thumbs)?[\s()]*",
        r["label"].lower()) and re.search(r"[A-Za-z]{3}", r["label"])]
    named = [r for r in named if not re.match(
        r"^(coleman deering album|dudley family album|bourne family album|image)", r["label"], re.I)]

    # pass 1: candidate surnames = last name-word of every label part
    known = set()
    for r in named:
        if is_group_photo(r["label"]):
            continue
        for part in re.split(r"\s*(?:,|&|\(|\)|\band\b|\bwith\b)\s*", r["label"]):
            toks = [t for t in name_tokens(part) if is_name_word(t)]
            if toks and toks[-1].lower() not in FIRST_NAMES:
                known.add(surname_key(toks[-1]))
        if r["album"]:
            known.update(surname_key(s) for s in album_surnames(r["album"]))

    people, groups = [], []
    for r in named:
        if is_group_photo(r["label"]):
            groups.append(r)
            continue
        for p in parse_label(r["label"], known):
            if not p["surname"] and r["album"]:
                p["hints"].append(f"first name only; in {r['album']} album")
            people.append({**r, **p})

    # families
    fam = defaultdict(lambda: {"display": None, "people": set(), "photos": 0, "albums": set()})
    for p in people:
        if not p["surname"]:
            continue
        k = surname_key(p["surname"])
        f = fam[k]
        f["display"] = f["display"] or p["surname"]
        f["people"].add(p["name"])
        f["photos"] += 1
        if p["album"]:
            f["albums"].add(p["album"])

    # links between families
    links = defaultdict(list)

    def link(a, b, why):
        ka, kb = surname_key(a), surname_key(b)
        if ka == kb or not ka or not kb:
            return
        key = tuple(sorted([ka, kb]))
        if why not in links[key]:
            links[key].append(why)

    by_photo = defaultdict(list)
    for p in people:
        by_photo[(p["folder"], p["file"])].append(p)
        for o in p["other_surnames"]:
            link(o, p["surname"], f"same person carries both names: {p['name']}")
        for h in p["hints"]:
            m = re.match(r"wife of (.+)", h)
            if m:
                link(name_tokens(m.group(1))[-1], p["surname"],
                     f"marriage: {p['name']} is {h}")
    for (folder, f), ps in by_photo.items():
        for a, b in combinations(ps, 2):
            if a["surname"] and b["surname"]:
                link(a["surname"], b["surname"],
                     f"pictured together: {a['name']} + {b['name']} ({f})")
    albums = {r["album"] for r in rows if r["album"]}
    for al in albums:
        for a, b in combinations(album_surnames(al), 2):
            link(a, b, f"grouped in one family album: '{al}'")

    disp = {k: v["display"] for k, v in fam.items()}

    def show(k):
        return disp.get(k) or k.capitalize()

    # ---- write outputs
    with open(os.path.join(out_dir, "people.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["person", "surname", "other_surnames_in_name",
                    "relationship_hints", "photo_label", "album", "folder", "file"])
        for p in sorted(people, key=lambda x: (surname_key(x["surname"]), x["name"])):
            w.writerow([p["name"], p["surname"], "; ".join(p["other_surnames"]),
                        "; ".join(p["hints"]), p["label"], p["album"] or "",
                        p["folder"], p["file"]])

    with open(os.path.join(out_dir, "families.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "people_count", "photo_count", "albums", "people"])
        for k, f in sorted(fam.items(), key=lambda kv: -len(kv[1]["people"])):
            w.writerow([f["display"], len(f["people"]), f["photos"],
                        "; ".join(sorted(f["albums"])), "; ".join(sorted(f["people"]))])

    with open(os.path.join(out_dir, "links.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family_a", "family_b", "evidence"])
        for (a, b), ev in sorted(links.items()):
            w.writerow([show(a), show(b), " | ".join(ev)])

    # connected clusters of families
    adj = defaultdict(set)
    for a, b in links:
        adj[a].add(b)
        adj[b].add(a)
    seen, clusters = set(), []
    for n in adj:
        if n in seen:
            continue
        stack, comp = [n], set()
        while stack:
            x = stack.pop()
            if x in comp:
                continue
            comp.add(x)
            stack.extend(adj[x] - comp)
        seen |= comp
        clusters.append(comp)
    clusters.sort(key=len, reverse=True)

    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write("# Brick Store Museum - family relationships (from filenames)\n\n")
        fh.write(f"- Image files scanned: {len(rows)}\n- Files with a name in the label: "
                 f"{len(named) - len(groups)}\n- Group/place photos: {len(groups)}\n"
                 f"- People entries: {len(people)}\n- Families (surnames): {len(fam)}\n\n")
        fh.write("## Connected family clusters\n\n")
        for i, c in enumerate(clusters, 1):
            fh.write(f"**Cluster {i}:** " + ", ".join(sorted(show(k) for k in c)) + "\n\n")
        fh.write("## Links between families\n\n")
        for (a, b), ev in sorted(links.items(), key=lambda kv: (show(kv[0][0]), show(kv[0][1]))):
            fh.write(f"- **{show(a)} - {show(b)}**\n")
            for e in ev:
                fh.write(f"  - {e}\n")
        fh.write("\n## Families with more than one person\n\n")
        for k, f in sorted(fam.items(), key=lambda kv: -len(kv[1]["people"])):
            if len(f["people"]) > 1:
                fh.write(f"- **{f['display']}** ({len(f['people'])}): "
                         + ", ".join(sorted(f["people"])) + "\n")
        fh.write("\n## Relationship notes written in labels\n\n")
        for p in people:
            if p["hints"]:
                fh.write(f"- {p['name']}: {'; '.join(p['hints'])}  _(file: {p['file']})_\n")

    print(f"Wrote people.csv, families.csv, links.csv, summary.md to {out_dir}")
    print(f"{len(people)} people entries, {len(fam)} families, {len(links)} links, "
          f"{len(clusters)} connected clusters")


if __name__ == "__main__":
    main()
