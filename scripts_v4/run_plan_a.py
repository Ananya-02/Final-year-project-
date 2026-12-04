"""Plan A on the PC, after gate G2: M6 and M4 (trained), M2 (check time), then the combination of what was kept.

.venv/Scripts/python.exe -u scripts_v4/run_plan_a.py      (rerun to resume: finished runs and verdicts are skipped)

1. Waits for gate G2 (logs/v4/g2_steps.log ends with DONE all) and stops if G2 failed.
2. For M6 and M4: trains 2 sizes x 3 seeds, then judges the change (scripts_v4/judge.py, PLAN_v4.md section 4).
3. Judges M2 on the baseline.
4. For each size, combines the kept changes: trains them together if two trained changes were kept, and judges
   the combination once more with the same rule. If the combination fails, the single kept change with the
   larger target gain is used (a decision fixed here, before any result).
5. Writes outputs/v4/changes/plan_a_choice.json, the input of the v4 freeze.
6. Waits up to 48 hours for scripts_v4/run_final.sh (the freeze and the fresh test) and runs it if it appears.
Steps go to logs/v4/plan_a_steps.log, each training run to logs/v4/train_<changes>_<run>_s<seed>.log.
"""
from pathlib import Path
import json
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
LOGS = ROOT / "logs" / "v4"
PLAN = yaml.safe_load((ROOT / "configs_v4" / "changes.yaml").read_text(encoding="utf-8"))
STORE = PLAN["baseline"]
CKPT = ROOT / "outputs" / "v4" / "checkpoints" / STORE
OUT = ROOT / "outputs" / "v4" / "changes"
TRAINED = ["M6_small_edit_iou_loss", "M4_distil_hash"]
CHECK = "M2_alignment_search"


def step(text: str) -> None:
    line = f"=== {text} {time.strftime('%Y-%m-%d %H:%M:%S')}"
    print(line, flush=True)
    with open(LOGS / "plan_a_steps.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(args: list[str], log: Path) -> None:
    with open(log, "a", encoding="utf-8") as f:
        code = subprocess.call([PY, "-u", *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if code:
        step(f"STOPPED: exit {code}, see {log.name}")
        sys.exit(code)


def train(changes: list[str], runs: list[str]) -> None:
    tag = "+".join(sorted(changes))
    for r in runs:
        for seed in PLAN["seeds"]:
            name = f"{r}_s{seed}"
            if (CKPT / tag / name / "result.json").is_file():
                continue
            step(f"train {tag} {name}")
            run(["scripts_v4/train.py", "--run", r, "--seed", str(seed), "--store", STORE, "--change", *changes],
                LOGS / f"train_{tag}_{name}.log")


def judge(changes: list[str], runs: list[str]) -> dict:
    tag = "+".join(sorted(changes))
    both = sorted(runs) == sorted(PLAN["runs"])
    path = OUT / (f"{tag}.json" if both else f"{tag}__" + "+".join(r.split("+")[0] for r in runs) + ".json")
    done = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    if done is None:
        step(f"judge {tag} {' '.join(runs)}")
        run(["scripts_v4/judge.py", "--change", *changes, "--runs", *runs], LOGS / f"judge_{tag}.log")
        done = json.loads(path.read_text(encoding="utf-8"))
    return done


def gain(verdict: dict) -> float:
    return sum(t["mean_gain"] for t in verdict["targets"].values())


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    step("waiting for G2")
    for _ in range(8 * 120):
        if "DONE all" in (LOGS / "g2_steps.log").read_text(encoding="utf-8"):
            break
        time.sleep(30)
    else:
        step("STOPPED: G2 did not finish in 8 hours")
        sys.exit(1)
    gate = json.loads((ROOT / "outputs" / "v4" / "gates" / f"G2_{STORE}.json").read_text(encoding="utf-8"))
    if not gate["pass"]:
        step("STOPPED: gate G2 failed, see outputs/v4/gates")
        sys.exit(1)
    step("G2 passed")
    runs = PLAN["runs"]
    verdicts = {}
    for change in TRAINED:
        train([change], runs)
        verdicts[change] = judge([change], runs)
    verdicts[CHECK] = judge([CHECK], runs)
    choice = {}
    for r in runs:
        kept = [c for c in [*TRAINED, CHECK] if verdicts[c]["sizes"][r]["keep"]]
        step(f"{r}: kept alone {kept or 'none'}")
        final = kept
        if len(kept) >= 2:
            trained = [c for c in kept if c != CHECK]
            if len(trained) >= 2:
                train(trained, [r])
            combo = judge(kept, [r])
            if not combo["sizes"][r]["keep"]:
                best = max(kept, key=lambda c: gain(verdicts[c]["sizes"][r]))
                step(f"{r}: the combination failed, keeping only {best}")
                final = [best]
            else:
                step(f"{r}: the combination passed")
        choice[r] = sorted(final)
    (OUT / "plan_a_choice.json").write_text(json.dumps({
        "choice": choice, "store": STORE, "rule": "docs_v4/PLAN_v4.md section 4, configs_v4/changes.yaml",
        "verdicts": {c: {r: v["sizes"][r]["keep"] for r in runs} for c, v in verdicts.items()}}, indent=2),
        encoding="utf-8")
    step(f"changes DONE: {choice}")
    final = ROOT / "scripts_v4" / "run_final.sh"
    for _ in range(48 * 120):
        if final.is_file():
            break
        time.sleep(30)
    else:
        step("STOPPED: no scripts_v4/run_final.sh after 48 hours")
        sys.exit(0)
    step("run_final.sh")
    bash = Path(r"C:\Program Files\Git\bin\bash.exe")
    if not bash.is_file():
        bash = Path.home() / "AppData" / "Local" / "Programs" / "Git" / "bin" / "bash.exe"
    with open(LOGS / "final_runner.log", "a", encoding="utf-8") as f:
        code = subprocess.call([str(bash), "scripts_v4/run_final.sh"], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    step(f"DONE all (run_final.sh exit {code})")


if __name__ == "__main__":
    main()
