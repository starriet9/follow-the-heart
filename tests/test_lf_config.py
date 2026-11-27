"""LLaMA-Factory configs carry the frozen recipe; the checker catches deviations and typos."""
import glob
import importlib.util
import os

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "check_lf_config", os.path.join(REPO, "scripts", "pipeline", "check_lf_config.py"))
ck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ck)
CONFIGS = sorted(glob.glob(os.path.join(REPO, "configs", "lf", "*.yaml")))


def test_all_configs_present():
    names = {os.path.splitext(os.path.basename(p))[0] for p in CONFIGS}
    assert names == set(ck.RUNS)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: os.path.basename(p))
def test_config_passes(path):
    sizes = [(560, 448), (560, 476), (504, 560), (560, 560), (560, 336), (560, 364)]
    _, _, errs = ck.check(path, sizes)
    assert errs == []


@pytest.mark.parametrize("old,new,needle", [
    ("lora_rank: 16", "lora_rank: 8", "lora_rank"),
    ("warmup_ratio: 0.1", "warmup_ratio: 0.03", "warmup_ratio"),
    ("lora_alpha: 32", "lora_alphaa: 32", "unexpected key 'lora_alphaa'"),
    ("dataset: camus_A", "dataset: camus_B", "dataset"),
    ("max_steps: 1200", "max_steps: 1100", "max_steps"),
    ("image_max_pixels: 1254400", "image_max_pixels: 200704", "image_max_pixels"),
    ("freeze_vision_tower: true", "freeze_vision_tower: false", "freeze_vision_tower"),
    ("seed: 0", "seed: 3", "seed"),
])
def test_checker_catches(tmp_path, old, new, needle):
    src = open(os.path.join(REPO, "configs", "lf", "vlm_a_seed0.yaml")).read()
    assert old in src
    p = tmp_path / "vlm_a_seed0.yaml"
    p.write_text(src.replace(old, new))
    _, _, errs = ck.check(str(p), [(560, 448)])
    assert any(needle in e for e in errs), errs


def test_unknown_size_and_wrong_adapter(tmp_path):
    src = open(os.path.join(REPO, "configs", "lf", "vlm_b.yaml")).read()
    p = tmp_path / "vlm_b.yaml"
    p.write_text(src + "adapter_name_or_path: run/vlm/x\n")
    _, _, errs = ck.check(str(p), [(561, 448)])
    assert any("adapter_name_or_path" in e for e in errs)
    assert any("561x448" in e for e in errs)
