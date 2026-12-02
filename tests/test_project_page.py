"""The project page (index.html): every local file it references exists, the width and height of its images equal
the sizes of the files, the link-preview image is a file of the repository, and the page loads no script, font,
style sheet or other resource from elsewhere; the only inline styles are the colored dots of the tiles; the facts of the
timeline equal the session's records, the commit times (where a git clone is available) and the log of changes."""
import os
import re
from html.parser import HTMLParser
from urllib.parse import urlparse

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(REPO, "index.html")
SITE = "https://starriet9.github.io/follow-the-heart/"


class _Refs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.imgs, self.links, self.meta, self.tags, self.sources = [], [], [], [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.tags.append((tag, a))
        if tag == "img":
            self.imgs.append(a)
        if tag == "source":   # the narrow-screen version of a picture
            self.sources.append(a)
        if tag == "a" and "href" in a:
            self.links.append(a["href"])
        if tag == "meta":
            self.meta.append(a)


def _parse():
    p = _Refs()
    p.feed(open(PAGE, encoding="utf-8").read())
    return p


def _local(url):
    u = urlparse(url)
    return not u.scheme and not u.netloc and not url.startswith("#") and not url.startswith("mailto:")


def test_page_exists_with_nojekyll():
    assert os.path.isfile(PAGE) and os.path.isfile(os.path.join(REPO, ".nojekyll"))


def test_local_references_exist():
    p = _parse()
    refs = [i["src"] for i in p.imgs] + [s["srcset"] for s in p.sources] + [h for h in p.links if _local(h)]
    assert refs
    for r in refs:
        assert os.path.isfile(os.path.join(REPO, r.split("#")[0])), r


def test_image_sizes_equal_the_files():
    from PIL import Image
    p = _parse()
    assert {i["src"] for i in p.imgs} >= {"figures/clip_two_recipes.gif", "figures/all_patients.png", "figures/clip_median_case.gif"}
    for i in p.imgs:
        with Image.open(os.path.join(REPO, i["src"])) as im:
            assert (int(i["width"]), int(i["height"])) == im.size, i["src"]
        assert i.get("alt"), i["src"]
    for s in p.sources:
        assert _local(s["srcset"]) and "," not in s["srcset"] and " " not in s["srcset"], s["srcset"]
        with Image.open(os.path.join(REPO, s["srcset"])) as im:
            assert (int(s["width"]), int(s["height"])) == im.size, s["srcset"]


def test_link_preview_image_is_a_file_of_the_repository():
    p = _parse()
    og = [m["content"] for m in p.meta if m.get("property") == "og:image"]
    assert len(og) == 1 and og[0].startswith(SITE)
    assert os.path.isfile(os.path.join(REPO, og[0][len(SITE):])), og[0]


def test_no_external_script_font_or_tracker():
    p = _parse()
    html = open(PAGE, encoding="utf-8").read()
    assert not [t for t, a in p.tags if t in ("script", "iframe", "object", "embed")]
    assert not [a for t, a in p.tags if t == "link"]                  # no style sheet, font or preload from elsewhere
    assert not re.search(r"@import|@font-face|url\(", html)
    for i in p.imgs:
        assert _local(i["src"]), i["src"]


@pytest.mark.parametrize("anchor", ["median"])
def test_in_page_anchor_exists(anchor):
    html = open(PAGE, encoding="utf-8").read()
    assert f'href="#{anchor}"' in html and f'id="{anchor}"' in html


def test_details_elements_and_the_only_inline_styles():
    """Each of the four findings is a details element whose summary is its lead-in (no script needed to open it). The only inline style
    attributes are the colored dots of the tiles, each a single background color equal to the figure's color of its
    arm (main recipe or vision-tower run, src/fth/figures.py V_ON_FRAME)."""
    p = _parse()
    tags = [t for t, a in p.tags]
    assert tags.count("details") == 4 and tags.count("summary") == 4
    styled = [(t, a) for t, a in p.tags if "style" in a]
    assert styled and all(t == "i" and a.get("class") == "dot" for t, a in styled), styled
    fig = open(os.path.join(REPO, "src", "fth", "figures.py"), encoding="utf-8").read()
    colors = dict(re.findall(r'(main|vt)="(#[0-9a-f]{6})"', re.search(r"V_ON_FRAME = dict\(([^)]*)\)", fig).group(1)))
    html = open(PAGE, encoding="utf-8").read()
    dots = re.findall(r'<i class="dot" style="([^"]*)"></i>([^<]*)<', html)
    assert len(dots) == len(styled)
    for style, label in dots:
        assert re.fullmatch(r"background:#[0-9a-f]{6}", style), style
        arm = "vt" if label == "mean IoU" else "main"    # the vision-tower tile labels its dot "mean IoU"
        assert style == "background:" + colors[arm], (style, label)


# ------------------------------------------------------------------ the timeline: facts the repository holds
def _timeline():
    html = open(PAGE, encoding="utf-8").read()
    return re.findall(r'<div class="ev[^"]*"><b>([^<]*)</b>([^<]*)<span class="when">([^<]*)</span></div>', html)


def _git_time(sha):
    """UTC commit time of a commit, or None where no git clone (with that commit) is available."""
    import shutil
    import subprocess
    from datetime import datetime, timezone
    if not os.path.isdir(os.path.join(REPO, ".git")) or not shutil.which("git"):
        return None
    r = subprocess.run(["git", "-C", REPO, "show", "-s", "--format=%cI", sha], capture_output=True, text=True)
    if r.returncode:
        return None
    return datetime.fromisoformat(r.stdout.strip()).astimezone(timezone.utc)


def test_timeline_has_the_four_steps():
    assert [t[0] for t in _timeline()] == ["Plan frozen", "Test session, one run", "Post hoc plan", "Post hoc analyses"]


def test_timeline_test_session_equals_its_records():
    """First and last time and number of stages from the session's log; 'none failed' from STATUS and the exit codes;
    50 patients from the data log."""
    from datetime import datetime
    ev = dict((t[0], t[1:]) for t in _timeline())["Test session, one run"]
    d = os.path.join(REPO, "predictions", "test")
    log = open(os.path.join(d, "logs", "pipeline.log"), encoding="utf-8").read().splitlines()
    ts = [datetime.strptime(re.match(r"\[([^\]]+)\]", ln).group(1), "%Y-%m-%dT%H:%M:%SZ") for ln in (log[0], log[-1])]
    assert ts[0].date() == ts[1].date()
    assert ev[1] == f"{ts[0]:%Y-%m-%d, %H:%M} to {ts[1]:%H:%M} UTC"
    done = [ln for ln in log if re.match(r"\[[^\]]+\] done ", ln)]
    rows = [ln.split("\t") for ln in open(os.path.join(d, "timings.tsv"), encoding="utf-8").read().splitlines() if ln]
    assert len(done) == len(rows) and all(r[-1] == "0" for r in rows)
    status = open(os.path.join(d, "STATUS"), encoding="utf-8").read()
    assert "failed: none" in status and "not started: none" in status
    data = open(os.path.join(d, "logs", "test_data.log"), encoding="utf-8").read()
    n = int(re.search(r"^patients (\d+) \(test expected (\d+)\)", data, re.M).group(1))
    assert ev[0] == f"{n} patients, {len(rows)} stages, none failed"
    assert n == 50


@pytest.mark.parametrize("step,sha", [("Plan frozen", "3867a62"), ("Post hoc plan", "b4cd22b")])
def test_timeline_commit_times(step, sha):
    """Commit times as recorded in the history (skipped where no git clone is available)."""
    t = _git_time(sha)
    if t is None:
        pytest.skip("no git clone with this commit")
    assert dict((e[0], e[2]) for e in _timeline())[step] == f"{t:%Y-%m-%d, %H:%M} UTC"


def test_timeline_post_hoc_dates_equal_the_log_of_changes():
    """The dated entries of PRESPEC.md's log of changes made with the test results known span the stated days."""
    pre = open(os.path.join(REPO, "PRESPEC.md"), encoding="utf-8").read()
    heads = re.findall(r"^\d+\. \*\*[^*]*\(([^)]*test results known[^)]*)\)\.\*\*", pre, re.M)
    days = sorted(d for h in heads for d in re.findall(r"\d{4}-\d{2}-\d{2}", h))
    assert days
    ev = dict((t[0], t[2]) for t in _timeline())["Post hoc analyses"]
    assert ev == f"{days[0]} to {days[-1][5:]}"
