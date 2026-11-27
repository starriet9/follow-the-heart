import json

import pytest

from fth.prompts import (VIEW_STRUCTURES, build_prompt, format_answer, index_key_for,
                         parse_answer, structure_for)

EXPECTED_LV_4CH = (
    "This is a single frame from a transthoracic echocardiogram, apical four-chamber view. "
    "Locate the left ventricular cavity: the blood-filled cavity of the left ventricle, bounded "
    "by the endocardial border and closed at the level of the mitral valve annulus. If you can "
    'locate it, answer with JSON {"present": true, "bbox_2d": [x1, y1, x2, y2]} giving exactly '
    "one bounding box in pixel coordinates of this image. If you cannot locate it, answer "
    '{"present": false}.')


def test_prompt_exact():
    assert build_prompt("4CH", "lv") == EXPECTED_LV_4CH


def test_prompt_walls():
    p = build_prompt("4CH", "septum")
    assert "apical four-chamber" in p and "Locate the mid interventricular septum: the middle " \
        "third, between base and apex, of the muscular wall that separates the left ventricle " \
        "from the right ventricle. If" in p
    p = build_prompt("2CH", "inferior")
    assert "apical two-chamber" in p and "mid left ventricular inferior wall" in p
    with pytest.raises(KeyError):
        build_prompt("2CH", "septum")


def test_structure_mapping_roundtrip():
    for view, structs in VIEW_STRUCTURES.items():
        for s in structs:
            assert structure_for(view, index_key_for(view, s)) == s


def test_format_answer():
    assert format_answer([10.4, 20.6, 100, 200]) == '{"present": true, "bbox_2d": [10, 21, 100, 200]}'
    assert json.loads(format_answer(None)) == {"present": False}


@pytest.mark.parametrize("text,status,box", [
    ('{"present": true, "bbox_2d": [10, 20, 110, 220]}', "box", [10, 20, 110, 220]),
    ('```json\n{"present": true, "bbox_2d": [10, 20, 110, 220]}\n```', "box", [10, 20, 110, 220]),
    ('```json\n[\n  {"bbox_2d": [5, 6, 50, 60], "label": "left ventricle"}\n]\n```', "box",
     [5, 6, 50, 60]),
    ('[{"bbox_2d": [1.5, 2.5, 3.5, 4.5]}]', "box", [1.5, 2.5, 3.5, 4.5]),
    ('{"present": true, "bbox_2d": [110, 220, 10, 20]}', "box", [10, 20, 110, 220]),  # swapped
    ('{"bbox_2d": [10, 220, 110, 20]}', "box", [10, 20, 110, 220]),  # y swapped only
    ('The box is [12, 34, 56, 78].', "box", [12, 34, 56, 78]),  # bare list fallback
    ('{"present": true, "bbox_2d": [10, 20, 10, 220]}', "zero_area", None),  # zero width
    ('{"present": true, "bbox_2d": [10, 20, 110, 20]}', "zero_area", None),  # zero height
    ('{"present": false}', "declined", None),
    ('```json\n{"present": false}\n```', "declined", None),
    ('{"present": False, "bbox_2d": [0, 0, 0, 0]}', "declined", None),  # zero box + declined
    ('{"present": false, "bbox_2d": [1, 2, 30, 40]}', "box", [1, 2, 30, 40]),  # usable box wins
    ("I cannot see the heart clearly.", "unparseable", None),
    ("", "unparseable", None),
    ('{"bbox_2d": [10, 20, 30]}', "unparseable", None),  # three numbers
    ("asdf [1, 2, x, 4] {{{", "unparseable", None),
])
def test_parse_answer(text, status, box):
    r = parse_answer(text)
    assert r["status"] == status
    if box is None:
        assert r["box"] is None
    else:
        assert r["box"] == pytest.approx(box)


def test_parse_answer_non_string():
    assert parse_answer(None) == {"status": "unparseable", "box": None}


def test_parse_roundtrip_with_formatter():
    assert parse_answer(format_answer([3, 4, 50, 60]))["box"] == [3, 4, 50, 60]
    assert parse_answer(format_answer(None))["status"] == "declined"
