"""scripts/pipeline/freeze_check.sh and the display-code rule (PRESPEC section 1): the display files
(scripts/make_figures.py, scripts/make_gif.py, src/fth/figures.py) must exist in the freeze
commit but may change after it; any other change under the frozen paths still fails."""
import os
import shutil
import subprocess

from helpers import REPO, run

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@invalid"]
DISPLAY = ("scripts/make_figures.py", "scripts/make_gif.py", "src/fth/figures.py")


def freeze_repo(t, drop=()):
    for d in ("scripts", "src", "configs"):
        shutil.copytree(os.path.join(REPO, d), t / d, ignore=shutil.ignore_patterns(
            "__pycache__", "*.egg-info"))
    (t / "results").mkdir()
    for f in ("main_recipe.json", "prior_train.json", "w0_gate.json"):
        shutil.copy(os.path.join(REPO, "results", f), t / "results" / f)
    for f in ("requirements-gpu.txt", "requirements.txt", "pyproject.toml"):
        shutil.copy(os.path.join(REPO, f), t / f)
    (t / "PRESPEC.md").write_text("Status: FROZEN\n")
    (t / "weights.sha256").write_text("0" * 64 + "  unet_seed0/model_last.pt\n")
    (t / ".gitignore").write_text("__pycache__/\n")
    for p in drop:
        (t / p).unlink()
    subprocess.run(["git", "init", "-q"], cwd=t, check=True)
    subprocess.run(GIT + ["add", "-A"], cwd=t, check=True)
    subprocess.run(GIT + ["commit", "-q", "-m", "freeze"], cwd=t, check=True)
    h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=t, capture_output=True, text=True,
                       check=True).stdout.strip()
    (t / "PRESPEC.frozen").write_text(h + "\n")
    return t


def check(t):
    return run(["bash", str(t / "scripts" / "pipeline" / "freeze_check.sh")], cwd=str(t))


def test_display_code_may_change_after_the_freeze(tmp_path):
    t = freeze_repo(tmp_path / "a")
    r = check(t)
    assert r.returncode == 0 and "freeze check OK" in r.stdout, r.stdout + r.stderr
    assert "display code changed" not in r.stdout
    for p in DISPLAY:                                  # every display file changed: still OK
        with open(t / p, "a") as f:
            f.write("\n# display change after the freeze\n")
    r = check(t)
    assert r.returncode == 0 and "freeze check OK" in r.stdout, r.stdout
    assert "display code changed since the freeze (allowed; log it in PRESPEC section 8)" in r.stdout
    assert all(os.path.basename(p) in r.stdout for p in DISPLAY), r.stdout
    # a non-display file next to them still fails, including the shared viz helpers and the
    # filler; the display changes stay allowed
    for p in ("src/fth/viz.py", "scripts/fill_wording.py", "scripts/pipeline/arms.tsv"):
        before = (t / p).read_bytes()
        with open(t / p, "a") as f:
            f.write("\n")
        r = check(t)
        assert r.returncode == 1 and "differs from the freeze commit" in r.stdout, (p, r.stdout)
        assert os.path.basename(p) in r.stdout and "make_gif" not in r.stdout.split(
            "differs from the freeze commit")[1], r.stdout
        (t / p).write_bytes(before)
    assert check(t).returncode == 0
    # an untracked file under a frozen path still fails
    (t / "src" / "fth" / "new_module.py").write_text("x = 1\n")
    r = check(t)
    assert r.returncode == 1 and "untracked files under frozen paths" in r.stdout, r.stdout


def test_display_files_must_be_in_the_freeze_commit(tmp_path):
    t = freeze_repo(tmp_path / "b", drop=("scripts/make_gif.py",))
    r = check(t)
    assert r.returncode == 1 and "lacks: scripts/make_gif.py" in r.stdout, r.stdout


def test_a_display_file_must_stay_a_regular_file(tmp_path):
    t = freeze_repo(tmp_path / "c")
    p = t / "scripts" / "make_gif.py"
    keep = p.read_bytes()
    (t / "elsewhere.py").write_bytes(keep)           # same content, outside the frozen paths
    p.unlink()
    p.symlink_to(t / "elsewhere.py")                  # replaced by a symlink
    r = check(t)
    assert r.returncode == 1, r.stdout
    assert ("display file scripts/make_gif.py is not a regular file (a symlink or a directory); "
            "refusing") in r.stdout
    p.unlink()
    p.mkdir()                                         # replaced by a directory
    (p / "x.py").write_text("x = 1\n")
    r = check(t)
    assert r.returncode == 1 and "display file scripts/make_gif.py is not a regular file" in \
        r.stdout, r.stdout
    (p / "x.py").unlink()
    p.rmdir()                                         # deleted: allowed, with the note
    r = check(t)
    assert r.returncode == 0 and "freeze check OK" in r.stdout, r.stdout
    assert "display code changed since the freeze (allowed; log it in PRESPEC section 8)" in r.stdout
    assert "make_gif.py" in r.stdout
    p.write_bytes(keep)                               # restored: no note
    r = check(t)
    assert r.returncode == 0 and "display code changed" not in r.stdout, r.stdout
