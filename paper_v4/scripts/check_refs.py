"""Check that every figure/table label is defined once and referenced."""
import glob
import os
import re

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
text = ""
for path in (glob.glob(os.path.join(HERE, "sec_*.tex"))
             + glob.glob(os.path.join(HERE, "tables", "*.tex"))
             + [os.path.join(HERE, "main.tex")]):
    text += open(path, encoding="utf-8").read()

labels = re.findall(r"\\label\{((?:fig|tab):[^}]+)\}", text)
refs = re.findall(r"\\ref\{((?:fig|tab):[^}]+)\}", text)
dups = sorted({x for x in labels if labels.count(x) > 1})
print("figure labels:", sum(x.startswith("fig:") for x in set(labels)))
print("table labels:", sum(x.startswith("tab:") for x in set(labels)))
print("duplicate labels:", dups)
print("defined but unreferenced:", sorted(set(labels) - set(refs)))
print("referenced but undefined:", sorted(set(refs) - set(labels)))
