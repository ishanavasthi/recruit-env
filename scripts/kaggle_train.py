"""Run ``examples/train_grpo.py`` on a free Kaggle GPU as a private notebook.

Kaggle script notebooks are a single file, so this builds one that embeds the
local ``examples/train_grpo.py`` and ``examples/warm_start.py``, installs
``recruitenv`` at a pinned commit plus TRL, and runs one of the two scripts
(``--script``, default ``train_grpo.py``) with the arguments given after
``--``. Outputs land in ``/kaggle/working/grpo`` and are fetched with
``kaggle kernels output``.

    # build only (inspect the folder before pushing)
    python scripts/kaggle_train.py build --slug recruitenv-grpo-pilot -- --max-steps 10

    # build and push (needs the Kaggle CLI and an API token)
    python scripts/kaggle_train.py push --slug recruitenv-grpo-pilot -- --max-steps 10

    # two arms in parallel, one per T4 (Kaggle's GPU notebooks have two)
    python scripts/kaggle_train.py push --slug recruitenv-grpo-easy \
        --arm "lr1e-6=--learning-rate 1e-6" --arm "lr1e-5=--learning-rate 1e-5" -- --max-minutes 600

    # SFT warm-up, evaluation and GRPO (examples/warm_start.py pipeline)
    python scripts/kaggle_train.py push --slug recruitenv-warm-start --script warm_start.py \
        --arm "plain=--base-eval" --arm "ranking=--ranking" -- --grpo --deadline-minutes 560

With arms, the arguments after ``--`` are shared and each arm adds its own;
arm ``N`` runs on GPU ``N`` and writes to ``/kaggle/working/grpo/<name>``,
with its console output in ``stdout.log`` there.

A private dataset or another notebook's output can be mounted under
``/kaggle/input`` with ``--dataset-source owner/slug`` or ``--kernel-source
owner/slug``. The GRPO timing pilot ran with ``--dataset-source``; a version
using ``--kernel-source`` stayed queued and was never seen running (the
dataset version also queued for hours first, for an unknown reason).
An argument written ``input:<path>`` becomes the first match for ``<path>``
under ``/kaggle/input``; the notebook stops before installing anything if
there is none, or if a model folder holds no weights. ``--hard-minutes`` kills
every run that is still going that many minutes after the notebook starts.

    # GRPO from the plain SFT model (a private dataset), 4 against 8 rollouts a step
    python scripts/kaggle_train.py push --slug recruitenv-grpo-from-sft \
        --dataset-source ishanavasthi/recruitenv-sft-plain --hard-minutes 52 \
        --arm "g4=--num-generations 4 --grad-accum 4" --arm "g8=--num-generations 8 --grad-accum 8" \
        -- --model input:recruitenv-sft-plain --seed-start 20000 --batch-size 1 --optim adafactor \
           --precision fp16 --max-completion-length 7000 --max-tool-calls 20 --max-minutes 38

    # full GRPO from the plain SFT model, then the held-out evaluation; learning rate 1e-6 against 3e-6
    G="--batch-size 1 --precision fp16 --num-generations 4 --grad-accum 4 --episodes 1000 \\
       --max-steps 1000 --lr-scheduler constant --save-every 20 --temperature 1.0"
    python scripts/kaggle_train.py push --slug recruitenv-grpo-full --script warm_start.py \
        --dataset-source ishanavasthi/recruitenv-sft-plain --hard-minutes 660 \
        --arm "lr1e-6=\"--grpo-args=$G --learning-rate 1e-6\"" \
        --arm "lr3e-6=\"--grpo-args=$G --learning-rate 3e-6\"" \
        -- --sft-model input:recruitenv-sft-plain --grpo --deadline-minutes 600 --eval-minutes 150

The notebook is private. It needs a phone-verified Kaggle account (for
internet access) and uses the T4 GPU. No tokens go into the notebook: the
model and the repository are public.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "examples" / "train_grpo.py"
SCRIPTS = {   # embedded file -> how its output folder is passed
    "train_grpo.py": ["--output-dir"],
    "warm_start.py": ["pipeline", "--out"],
}
DEFAULT_REF = "2bd9e4a"     # 4.0.0; the package the notebook installs
# The versions every recorded run so far used (torch comes with the Kaggle image).
PACKAGES = ["trl==1.19.0", "transformers==5.20.2", "datasets", "accelerate"]

KERNEL_TEMPLATE = '''\
# Built by scripts/kaggle_train.py in the recruit-env repository. Do not edit.
import os, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
started = time.monotonic()
hard_minutes = {hard_minutes!r}
INPUT = Path("/kaggle/input")


def resolve_input(arg):
    """``input:<path>`` -> the first match for <path> under /kaggle/input; stop if missing or empty."""
    if not arg.startswith("input:"):
        return arg
    rel = arg[len("input:"):].strip("/")
    hits = sorted(p for p in INPUT.glob("**/" + rel))
    if not hits:
        subprocess.run(["find", str(INPUT), "-maxdepth", "6"])
        sys.exit(f"{{rel}} not found under {{INPUT}}")
    path = hits[0]
    if path.is_dir() and (path / "config.json").exists():
        sizes = {{f.name: f.stat().st_size for f in path.iterdir() if f.is_file()}}
        print(f"input {{path}}:", sizes, flush=True)
        if not any(n.endswith(".safetensors") and b > 100 * 2**20 for n, b in sizes.items()):
            sys.exit(f"{{path}} holds no model weights")
    return str(path)


def wait(proc):
    """Wait for ``proc``; kill it once the notebook has run ``hard_minutes``."""
    if not hard_minutes:
        return proc.wait()
    try:
        return proc.wait(timeout=max(hard_minutes * 60 - (time.monotonic() - started), 1))
    except subprocess.TimeoutExpired:
        print(f"hard limit of {{hard_minutes}} min reached; killing", flush=True)
        proc.kill()
        proc.wait()
        return 124


train_args = [resolve_input(a) for a in {train_args!r}]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", {install!r}, *{packages!r}], check=True)
for name, text in {sources!r}.items():
    Path(name).write_text(text)
run = {run!r}
arms = [(name, [resolve_input(a) for a in extra]) for name, extra in {arms!r}]
if not arms:
    argv = [sys.executable, *run, "/kaggle/working/grpo", *train_args]
    print("running:", " ".join(argv), flush=True)
    sys.exit(wait(subprocess.Popen(argv)))

procs = []
for gpu, (name, extra) in enumerate(arms):
    out = Path("/kaggle/working/grpo") / name
    out.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, *run, str(out), *train_args, *extra]
    print(f"arm {{name}} on GPU {{gpu}}:", " ".join(argv), flush=True)
    log = open(out / "stdout.log", "w")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    procs.append((name, subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env), log))
codes = {{}}
for name, proc, log in procs:
    codes[name] = wait(proc)
    log.close()
    print(f"arm {{name}} exited with {{codes[name]}}", flush=True)
sys.exit(max(codes.values()))
'''


def parse_arm(spec: str) -> tuple[str, list[str]]:
    """``"name=--learning-rate 1e-5"`` -> ``("name", ["--learning-rate", "1e-5"])``."""
    name, _, extra = spec.partition("=")
    if not name or not name.replace("-", "").replace("_", "").replace(".", "").isalnum():
        raise ValueError(f"bad arm name in {spec!r}")
    return name, shlex.split(extra)


def build(slug: str, owner: str, ref: str, train_args: list[str], folder: Path,
          arms: list[tuple[str, list[str]]] | None = None, script: str = "train_grpo.py",
          kernel_sources: list[str] | None = None, hard_minutes: float = 0,
          dataset_sources: list[str] | None = None) -> Path:
    if script not in SCRIPTS:
        raise ValueError(f"script must be one of {sorted(SCRIPTS)}")
    folder.mkdir(parents=True, exist_ok=True)
    kernel = KERNEL_TEMPLATE.format(
        install=f"recruitenv @ git+https://github.com/ishanavasthi/recruit-env@{ref}",
        packages=PACKAGES,
        sources={name: (TRAIN_SCRIPT.parent / name).read_text() for name in SCRIPTS},
        run=[script, *SCRIPTS[script]],
        train_args=train_args,
        arms=[list(a) for a in arms or []],
        hard_minutes=hard_minutes,
    )
    compile(kernel, "kernel.py", "exec")
    (folder / "kernel.py").write_text(kernel)
    meta = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "machine_shape": "",
        "dataset_sources": list(dataset_sources or []),
        "competition_sources": [],
        "kernel_sources": list(kernel_sources or []),
        "model_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return folder


def main() -> None:
    argv = sys.argv[1:]
    train_args: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, train_args = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=["build", "push"])
    ap.add_argument("--slug", required=True, help="notebook slug, e.g. recruitenv-grpo-easy")
    ap.add_argument("--owner", default="ishanavasthi", help="Kaggle username")
    ap.add_argument("--ref", default=DEFAULT_REF, help="recruit-env commit to install")
    ap.add_argument("--folder", type=Path, default=None, help="build folder (default outputs/kaggle/<slug>)")
    ap.add_argument("--kaggle", default="kaggle", help="Kaggle CLI command")
    ap.add_argument("--script", default="train_grpo.py", choices=sorted(SCRIPTS), help="embedded script to run")
    ap.add_argument("--kernel-source", action="append", default=[], metavar="OWNER/SLUG",
                    help="mount another notebook's output under /kaggle/input")
    ap.add_argument("--dataset-source", action="append", default=[], metavar="OWNER/SLUG",
                    help="mount a Kaggle dataset under /kaggle/input")
    ap.add_argument("--hard-minutes", type=float, default=0,
                    help="kill every run this many minutes after the notebook starts (0 = no limit)")
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=ARGS",
                    help="run several configurations in parallel, one per GPU (at most 2 on Kaggle)")
    args = ap.parse_args(argv)

    arms = [parse_arm(a) for a in args.arm]
    if len(arms) > 2:
        ap.error("Kaggle GPU notebooks have two GPUs; use at most two arms")
    folder = build(args.slug, args.owner, args.ref, train_args,
                   args.folder or ROOT / "outputs" / "kaggle" / args.slug, arms, args.script,
                   args.kernel_source, args.hard_minutes, args.dataset_source)
    print(f"built {folder}")
    if args.action == "push":
        cmd = [*shlex.split(args.kaggle), "kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4"]
        sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
