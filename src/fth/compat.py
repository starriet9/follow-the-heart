"""Reading outputs written by earlier code (British spelling of keys).

Analysis outputs produced before the switch to American spelling (for example metrics.json of a
session-1 pod, or a W0 gate file) use keys such as "centred", "r_sys_uncentred" or "centre_hit".
load_json() returns the same content with those keys spelled the American way; values are left
unchanged. Outputs are always written with American keys.
"""
import json
import re

_KEY_RX = [(re.compile(b), a) for b, a in (
    ("centred", "centered"), ("centring", "centering"), ("centre", "center"),
    ("normalised", "normalized"), ("normalising", "normalizing"),
    ("normalisation", "normalization"), ("labelled", "labeled"), ("labelling", "labeling"),
    ("grey", "gray"), ("colour", "color"), ("analysed", "analyzed"))]


def american_key(k):
    if not isinstance(k, str):
        return k
    for rx, a in _KEY_RX:
        k = rx.sub(a, k)
    return k


def american_keys(obj):
    """Copy of a JSON-like object with every dict key in American spelling (values unchanged).
    Two keys that would map to the same name is an error."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            ak = american_key(k)
            if ak in out:
                raise ValueError(f"keys {k!r} and an existing {ak!r} collide")
            out[ak] = american_keys(v)
        return out
    if isinstance(obj, list):
        return [american_keys(v) for v in obj]
    return obj


def load_json(path):
    with open(path) as f:
        return american_keys(json.load(f))
