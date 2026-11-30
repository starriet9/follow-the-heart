"""Helpers of the post hoc vision-tower cross-validation tests (posthoc/vt_cv/); a module name
of its own, so that these tests can run in one pytest command with other test folders."""
import os
import shutil
import subprocess
import sys


HERE = os.path.dirname(os.path.abspath(__file__))
VTCV = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(VTCV))
FREEZE = "3867a62953d6561436395dfea9ca0f2a8214a902"
PATCH = os.path.join(VTCV, "pod.patch")
sys.path.insert(0, VTCV)


def have_freeze_commit():
    if not shutil.which("git") or not os.path.isdir(os.path.join(REPO, ".git")):
        return False
    r = subprocess.run(["git", "-C", REPO, "cat-file", "-e", f"{FREEZE}^{{commit}}"],
                       capture_output=True)
    return r.returncode == 0


def freeze_tree(dest):
    """The files of the freeze commit: a clean git archive when the repository and the commit are
    available, else (a public copy without history) the tree's own src/, scripts/, configs/,
    which scripts/pipeline/freeze_check.sh keeps equal to the freeze commit."""
    os.makedirs(dest, exist_ok=True)
    if have_freeze_commit():
        arch = subprocess.run(["git", "-C", REPO, "archive", FREEZE], capture_output=True,
                              check=True).stdout
        subprocess.run(["tar", "-xf", "-", "-C", dest], input=arch, check=True)
        return "git archive"
    for d in ("src", "scripts", "configs"):
        shutil.copytree(os.path.join(REPO, d), os.path.join(dest, d),
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"))
    for f in ("pyproject.toml",):
        shutil.copy(os.path.join(REPO, f), dest)
    return "copy of the tree"


def apply_patch(tree, check_only=False):
    args = ["git", "apply"] + (["--check"] if check_only else []) + [PATCH]
    return subprocess.run(args, cwd=tree, capture_output=True, text=True)
