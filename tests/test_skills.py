import json
import sys

from conftest import ROOT
from mechprover import skills
from umr_gym.actions import Actions


def test_public_libraries(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["skills", "--umr-root", str(ROOT / "vendor/UMR-Language"), "--out", str(tmp_path)])
    skills.main()
    pairs = Actions.load("skill", tmp_path / "library.json")
    assert pairs.expand("umr_macro", {"id": "D06", "atoms": [14, 3, 4, 2]}) == [
        {"moves": "PAIR(14,3); SPLIT(3,4->4)"}, {"moves": "PAIR(4,3); SPLIT(3,2->2)"}]
    recursive = Actions.load("recursive", tmp_path / "recursive_library.json")
    entries = json.loads((tmp_path / "recursive_library.json").read_text())
    composed = [k for k, v in entries.items() if "body" in v]
    assert composed and all(recursive.width(k) >= 4 for k in composed)
