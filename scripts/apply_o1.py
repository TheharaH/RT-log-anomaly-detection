# apply_o1.py  (extra option O1: pad short windows on the LEFT instead of the right)
# Edits deep-loglizer's preprocess.py so that FeatureExtractor can pad on either side.
#   ext.pad_side = "right"  -> the shipped behaviour (default, nothing changes)
#   ext.pad_side = "left"   -> O1: the PADDING ids come first, the real keys last
# The edited place is marked "DEEPLOG-O1". The script refuses to run twice and checks its anchor.
#
# Usage:  python scripts/apply_o1.py deep-loglizer/deeploglizer/common/preprocess.py
import py_compile
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "deep-loglizer/deeploglizer/common/preprocess.py"
src = open(path).read()
assert "DEEPLOG-O1" not in src, "preprocess.py is already patched"

OLD = '                    window.extend(["PADDING"] * (self.window_size - len(window)))\n'
NEW = (
    '                    # DEEPLOG-O1: pad side is a switch; "right" is the shipped behaviour\n'
    '                    pad = ["PADDING"] * (self.window_size - len(window))\n'
    '                    if getattr(self, "pad_side", "right") == "left":\n'
    '                        window = pad + window\n'
    '                    else:\n'
    '                        window = window + pad\n'
)
assert src.count(OLD) == 1, f"expected exactly one anchor line, found {src.count(OLD)}"
open(path, "w").write(src.replace(OLD, NEW))
py_compile.compile(path, doraise=True)
print("Patched and compiled OK:", path)
print("Marked places:", open(path).read().count("DEEPLOG-O1"))
