"""Replace machine-specific paths in saved notebook outputs (home folder, conda env,
R_HOME, data location) with placeholders, so committed notebooks don't carry them.
run_all.sh calls this after executing the notebooks."""
import json, os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import config  # noqa: E402

subs = [(str(config.BIDS_ROOT.parent) + "/", "<data>/"), (sys.prefix + "/", "<env>/")]
if os.environ.get("R_HOME"):
    subs.append((os.environ["R_HOME"], "<R_HOME>"))
subs.append((str(Path.home()) + "/", "~/"))


def clean(x):
    if isinstance(x, str):
        for a, b in subs:
            x = x.replace(a, b)
        return x
    if isinstance(x, list):
        return [clean(i) for i in x]
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    return x


for p in sorted(REPO.glob("analysis/*/*.ipynb")):
    nb = json.loads(p.read_text())
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            c["outputs"] = clean(c.get("outputs", []))
    p.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("cleaned local paths from notebook outputs")
