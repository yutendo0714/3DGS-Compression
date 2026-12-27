"""interim.py <run folder> <out folder>: a checkpoint.pt in the final one's form out of a running E093 head training's saved state (resume.pt), for rehearsals of the steps that come after it."""
import json, shutil, sys
from pathlib import Path
import torch
from gsclab import fcgs_train as T

run, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
shutil.copyfile(run / "resume.pt", out / "resume_copy.pt")
launch = json.loads((run / "launch.json").read_text())
cfg = T.load_config(launch["config"], launch["overrides"] if isinstance(launch["overrides"], list) else json.loads(launch["overrides"].replace("'", '"')))
s = torch.load(out / "resume_copy.pt", map_location="cpu", weights_only=False)
print({k: type(v).__name__ for k, v in s.items()}, "step", s["step"], "seconds", s["seconds"])
print({a: {t: (len(v), sum(x.numel() for x in v.values())) for t, v in per.items()} for a, per in s["readers"].items()})
torch.save({"readers": s["readers"], "cfg": cfg, "key": s["key"], "train_seconds": s["seconds"]}, out / "checkpoint.pt")
(out / "resume_copy.pt").unlink()
print("written", out / "checkpoint.pt", (out / "checkpoint.pt").stat().st_size)
