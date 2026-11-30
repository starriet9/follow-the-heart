"""The project page (index.html): every local file it references exists, the width and height of its images equal
the sizes of the files, the link-preview image is a file of the repository, and the page loads no script, font,
style sheet or other resource from elsewhere."""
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
