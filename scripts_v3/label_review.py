"""Human label review. The page is offline and hides the project's labels from the reviewers.

python scripts_v3/label_review.py make                         # outputs/v3/review/review.html
python scripts_v3/label_review.py score A.csv B.csv            # two reviewers (or one file)

Each reviewer opens review.html, types a name, answers every pair alone and saves a CSV. "score" then
reports how often the reviewers agree with each other (Cohen's kappa) and with the project's labels. It
changes no label. Only training and validation photos are used. The page holds photos of people, so it
stays on this PC: it is not in git and must not be shared or published.
"""
from pathlib import Path
import argparse
import base64
import html
import io
import json
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.recipes import Job, Maker, TinyRoundTrip  # noqa: E402
from scripts_v3.extract import FIELDS, TAESD_REVISION  # noqa: E402

OUT = ROOT / "outputs" / "v3" / "review"
PER_GROUP = 12
SIDE = 420
ANSWERS = {"none": "No visible change", "harmless": "Only small quality, colour or texture changes",
           "semantic": "The content changed (something added, removed or replaced)", "unsure": "Not sure"}
# which project label each answer supports; "unsure" supports none of them
MEANING = {"none": {"benign", "harmless_regen"}, "harmless": {"benign", "harmless_regen"},
           "semantic": {"semantic_edit"}}


def choose(items: pd.DataFrame, per_group: int = PER_GROUP, seed: int = 2522) -> pd.DataFrame:
    """The same number of pairs from each dataset, label and recipe type, in a random order."""
    d = items[items["label"].isin(["harmless_regen", "semantic_edit", "ambiguous", "benign"])].copy()
    kind = d["recipe"].str.split(":").str[0].replace({"edit+": "processed edit", "made": "made-up edit"})
    d["group"] = np.where(d["label"] == "benign", "benign",
                          d["dataset"] + " | " + d["label"] + " | " + kind)
    parts = [g.sample(min(per_group, len(g)), random_state=seed) for _, g in d.groupby("group", sort=True)]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def as_data_url(img: Image.Image) -> str:
    img = img.copy()
    img.thumbnail((SIDE, SIDE), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def page(pairs: list[dict]) -> str:
    """pairs: {"number", "ref", "query"}. Nothing in the page shows the label, dataset or recipe."""
    cards = []
    for p in pairs:
        buttons = "".join(f'<label><input type="radio" name="p{p["number"]}" value="{k}"> '
                          f'{html.escape(v)}</label>' for k, v in ANSWERS.items())
        cards.append(f'<section data-n="{p["number"]}"><h2>Pair {p["number"]} of {len(pairs)}</h2>'
                     f'<div class="images"><figure><img src="{p["ref"]}" alt="Original"><figcaption>Original'
                     f'</figcaption></figure><figure><img src="{p["query"]}" alt="Second image"><figcaption>'
                     f'Second image</figcaption></figure></div><div class="answers">{buttons}</div></section>')
    return PAGE.replace("@@CARDS@@", "\n".join(cards)).replace("@@COUNT@@", str(len(pairs)))


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Label review</title><style>
body{font:16px/1.5 system-ui,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#1b1f24}
header{position:sticky;top:0;background:#fff;padding:12px 0;border-bottom:1px solid #ccc}
section{padding:20px 0;border-bottom:1px solid #ddd}.images{display:flex;gap:12px;flex-wrap:wrap}
figure{margin:0}img{max-width:100%;border:1px solid #ddd}.answers{display:grid;gap:6px;margin-top:10px}
label{cursor:pointer}button{font:inherit;padding:6px 14px}</style></head><body>
<header><label>Reviewer name: <input id="who" autocomplete="off"></label>
<button id="save">Save answers as CSV</button> <span id="left"></span></header>
<p>Compare the two images in each pair and choose one answer. Work alone and do not discuss the pairs
until both reviewers have finished. Crops, blur, compression and colour changes are not content changes.
Your answers are kept in this browser only, until you save them.</p>
@@CARDS@@
<script>
const total=@@COUNT@@,key="is-mlph-v3-review";
const saved=JSON.parse(localStorage.getItem(key)||"{}");
const left=()=>{document.getElementById("left").textContent=
  Object.keys(saved).length+" of "+total+" answered"};
for(const [n,v] of Object.entries(saved)){const e=document.querySelector(`input[name=p${n}][value=${v}]`);
  if(e)e.checked=true}
document.addEventListener("change",e=>{if(e.target.type!=="radio")return;
  saved[e.target.name.slice(1)]=e.target.value;localStorage.setItem(key,JSON.stringify(saved));left()});
document.getElementById("save").addEventListener("click",()=>{
  const who=document.getElementById("who").value.trim().replace(/[^\\w-]+/g,"_");
  if(!who){alert("Type your name first.");return}
  const rows=Object.entries(saved).map(([n,v])=>n+","+v);
  if(rows.length<total&&!confirm((total-rows.length)+" pairs have no answer. Save anyway?"))return;
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob(["number,answer\\n"+rows.join("\\n")+"\\n"],{type:"text/csv"}));
  a.download="review_"+who+".csv";a.click()});
left();
</script></body></html>
"""


def make() -> None:
    items = pd.read_parquet(ROOT / "data" / "v3" / "items_clean.parquet")
    if not set(items["split"]) <= {"train", "val"}:
        raise SystemExit("only training and validation photos may be reviewed")
    models = {"taesd": TinyRoundTrip(revision=TAESD_REVISION)}
    pairs, key = [], []
    for r in choose(items).itertuples():
        maker = Maker(r.ref_path, models)
        made = maker.make(Job(**{f: getattr(r, f) for f in FIELDS}))
        if made is None:        # a made-up edit that could not be made visible is not in the data either
            continue
        number = len(pairs) + 1
        pairs.append({"number": number, "ref": as_data_url(maker.ref), "query": as_data_url(made.image)})
        key.append({"number": number, "image_id": r.image_id, "label": r.label, "group": r.group})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "review.html").write_text(page(pairs), encoding="utf-8")
    pd.DataFrame(key).to_csv(OUT / "answer_key.csv", index=False)     # reviewers should not open this file
    print(f"DONE pairs={len(pairs)}, {(OUT / 'review.html').stat().st_size / 1e6:.1f} MB, in {OUT}")


def kappa(a: pd.Series, b: pd.Series) -> float:
    """Cohen's kappa: agreement between two reviewers beyond what chance would give (1 is perfect)."""
    table = pd.crosstab(a, b).reindex(index=list(ANSWERS), columns=list(ANSWERS), fill_value=0).to_numpy(float)
    n = table.sum()
    observed, chance = np.trace(table) / n, (table.sum(0) * table.sum(1)).sum() / n ** 2
    return float("nan") if chance == 1 else float((observed - chance) / (1 - chance))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a share. It also works for small samples and for 0 or n."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(0, mid - half)), float(min(1, mid + half))


def score(files: list[Path], key: pd.DataFrame) -> dict:
    """Ambiguous items have no project label to check. For them, only the share of each answer is shown."""
    answers = []
    for f in files:
        a = pd.read_csv(f)
        if a["number"].duplicated().any() or not a["answer"].isin(list(ANSWERS)).all():
            raise SystemExit(f"{f} has repeated numbers or unknown answers")
        if not set(a["number"]) <= set(key["number"]):
            raise SystemExit(f"{f} has numbers that are not in this review")
        answers.append(a.set_index("number")["answer"])
    out: dict = {"reviewers": len(files), "answered": [len(a) for a in answers], "pairs": len(key)}
    if len(answers) == 2:
        both = answers[0].index.intersection(answers[1].index)
        out["answered_by_both"] = len(both)
        if len(both):
            x, y = answers[0][both], answers[1][both]
            out["agreement"], out["kappa"] = float((x == y).mean()), kappa(x, y)
        agreed = answers[0][both][answers[0][both] == answers[1][both]]   # disagreements are not decided here
    else:
        agreed = answers[0]
    k = key.set_index("number").loc[agreed.index]
    groups = []
    for name, g in k.groupby("group"):
        given = agreed[g.index]
        row = {"group": name, "agreed_answers": len(g), **{v: int((given == v).sum()) for v in ANSWERS}}
        if (g["label"] != "ambiguous").all():
            usable = given[given != "unsure"]
            wrong = sum(g.at[n, "label"] not in MEANING[v] for n, v in usable.items())
            row["label_not_supported"] = wrong
            if len(usable):
                row["share_not_supported"] = wrong / len(usable)
                row["low"], row["high"] = wilson(wrong, len(usable))
        groups.append(row)
    out["groups"] = groups
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("make")
    s = sub.add_parser("score")
    s.add_argument("files", nargs="+", type=Path)
    args = ap.parse_args()
    if args.step == "make":
        make()
        return
    if len(args.files) > 2:
        raise SystemExit("give one or two files")
    res = score(args.files, pd.read_csv(OUT / "answer_key.csv"))
    (OUT / "review_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print({k: v for k, v in res.items() if k != "groups"})
    print(pd.DataFrame(res["groups"]).to_string(index=False))
    if len(args.files) == 1:
        print("One reviewer only: there is no agreement check, so this is weaker evidence.")
    print("No label was changed.")


if __name__ == "__main__":
    main()
