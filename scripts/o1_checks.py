# o1_checks.py  (checks for extra option O1: left padding)
import logging
import os
import sys

repo = sys.argv[1] if len(sys.argv) > 1 else "deep-loglizer"
sys.path.insert(0, os.path.abspath(repo))
logging.basicConfig(level=logging.WARNING)

from deeploglizer.common.preprocess import FeatureExtractor

train = {"a": {"templates": list("ABCDEFGHIJKL"), "label": 0}}
test = {"long": {"templates": list("ABCDEFGHIJKL"), "label": 0},
        "short": {"templates": list("ABC"), "label": 1}}


def run(side):
    ext = FeatureExtractor(label_type="next_log", feature_type="sequentials", window_size=10, stride=1)
    if side is not None:
        ext.pad_side = side
    ext.fit_transform({k: dict(v, templates=list(v["templates"])) for k, v in train.items()})
    out = ext.transform({k: dict(v, templates=list(v["templates"])) for k, v in test.items()}, datatype="test")
    inv = {v: k for k, v in ext.log2id_train.items()}
    show = lambda ws: ["".join("." if x == "PADDING" else x for x in w) for w in ws]
    return out, show


for side in (None, "right", "left"):
    out, show = run(side)
    print(f"pad_side={side!s:6}  short session ABC -> {show(out['short']['windows'])} predicts {out['short']['window_labels']}")
    print(f"{'':16}12-key session -> {show(out['long']['windows'])}")
    if side in (None, "right"):
        assert show(out["short"]["windows"]) == ["AB........"], "right padding must be unchanged"
    else:
        assert show(out["short"]["windows"]) == ["........AB"], "left padding must put the keys last"
        assert show(out["long"]["windows"])[-1].startswith("."), "tail window of a long session is left padded"
# long-session full windows must be identical in all variants
o_r, _ = run("right")
o_l, _ = run("left")
assert o_r["long"]["windows"][:2] == o_l["long"]["windows"][:2], "full windows must not change"
assert o_r["long"]["window_labels"] == o_l["long"]["window_labels"], "labels must not change"
assert o_r["short"]["window_labels"] == o_l["short"]["window_labels"]
print("O1 checks OK: default == right; left only moves the padding; full windows and labels unchanged")
