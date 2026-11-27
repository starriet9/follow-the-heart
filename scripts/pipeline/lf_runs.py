"""The LoRA runs of the study: one table, used to write configs/lf/*.yaml (make_lf_configs.py)
and to check them (check_lf_config.py).

Every VLM run has two stages (design of 2026-11-26):
  stage 1 '<run>'     the 3-epoch recipe, from the base model;
  stage 2 '<run>_s2'  3 more epochs from the stage-1 final adapter, fresh optimizer, a second
                      cosine cycle with warmup ratio 0.1.
Adapters are saved once per epoch, so stage 1 gives epochs 1-3 and stage 2 epochs 4-6.
Official-split runs train on 6,400 samples (400 steps per epoch, 1,200 per stage); VLM-B and
VLM-C keep the same number of optimizer steps as VLM-A. Fold runs (cross-validation over the
training patients) train on 320 patients = 5,120 samples, i.e. 320 steps per epoch, 960 per stage.
"""
N_FOLDS = 5
STEPS_PER_EPOCH = {"official": 400, "fold": 320}


def _run(dataset, seed=0, kind="official", vision=False):
    spe = STEPS_PER_EPOCH[kind]
    return {"dataset": dataset, "seed": seed, "kind": kind, "steps": 3 * spe, "save_steps": spe,
            "freeze_vision_tower": not vision}


RUNS = {
    "vlm_a_seed0": _run("camus_A", 0),
    "vlm_a_seed1": _run("camus_A", 1),
    "vlm_a_vt": _run("camus_A", 0, vision=True),
    "vlm_a_vt_seed1": _run("camus_A", 1, vision=True),   # optional second seed of the vt recipe
    "vlm_b": _run("camus_B", 0),
    "vlm_c": _run("camus_C", 0),
    **{f"vlm_a_fold{k}": _run(f"camus_A_fold{k}", 0, kind="fold") for k in range(N_FOLDS)},
}
SMOKES = {"smoke": False, "smoke_vt": True}   # name -> LoRA on the vision tower
SMOKE_STEPS = 20


def stage2(run):
    return f"{run}_s2"


def checkpoint_dir(run, epoch):
    """Relative path (from run/vlm and run/weights/vlm) of a run's adapter after `epoch` (1-6)."""
    r = RUNS[run]
    if not 1 <= epoch <= 6:
        raise ValueError("epoch must be 1..6")
    name = run if epoch <= 3 else stage2(run)
    return f"{name}/checkpoint-{r['save_steps'] * (epoch if epoch <= 3 else epoch - 3)}"


def expected(name):
    """Expected values of the config named `name` (a run, a stage-2 run or a smoke)."""
    if name in SMOKES:
        return {"dataset": "camus_A", "seed": 0, "max_steps": SMOKE_STEPS, "save_strategy": "no",
                "freeze_vision_tower": not SMOKES[name], "adapter_name_or_path": None}
    base = name[:-3] if name.endswith("_s2") else name
    if base not in RUNS:
        raise KeyError(name)
    r = RUNS[base]
    out = {"dataset": r["dataset"], "seed": r["seed"], "max_steps": r["steps"],
           "save_strategy": "steps", "save_steps": r["save_steps"],
           "freeze_vision_tower": r["freeze_vision_tower"], "adapter_name_or_path": None}
    if name.endswith("_s2"):
        out["adapter_name_or_path"] = f"run/vlm/{base}/checkpoint-{r['steps']}"
    return out


def all_config_names():
    return list(SMOKES) + [n for r in RUNS for n in (r, stage2(r))]


def arm_name(run, epoch):
    """Prediction/arm name with the training length explicit: vlm_a_seed0 -> vlm_a_ep<E>,
    other official runs -> <run>_ep<E>, fold runs -> vlm_ep<E> (inside the fold's folder)."""
    if run == "vlm_a_seed0":
        return f"vlm_a_ep{epoch}"
    if RUNS[run]["kind"] == "fold":
        return f"vlm_ep{epoch}"
    return f"{run}_ep{epoch}"


def fold_of_run(run):
    return int(run[len("vlm_a_fold"):]) if RUNS[run]["kind"] == "fold" else None


def _cli():
    import sys
    cmd, *args = sys.argv[1:]
    if cmd == "steps":            # steps CONFIG_NAME -> "max_steps save_steps"
        e = expected(args[0])
        print(e["max_steps"], e.get("save_steps", 0))
    elif cmd == "checkpoint":     # checkpoint RUN EPOCH -> relative adapter dir
        print(checkpoint_dir(args[0], int(args[1])))
    elif cmd == "arm":            # arm RUN EPOCH -> arm name
        print(arm_name(args[0], int(args[1])))
    elif cmd == "fold":           # fold RUN -> fold index or -1
        f = fold_of_run(args[0])
        print(-1 if f is None else f)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    _cli()
