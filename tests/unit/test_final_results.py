import json
from pathlib import Path

import pytest

from vqa_explanation.demo.final_results import SCHEMA, SOURCES, build_final_results

ROOT = Path(__file__).resolve().parents[2]
WEB_FILE = ROOT / "web/src/lib/final-results.json"


def test_web_final_results_are_internally_consistent():
    data = json.loads(WEB_FILE.read_text("utf-8"))
    assert data["schema"] == SCHEMA
    assert set(data["sources"]) == set(SOURCES)
    assert all(len(s["sha256"]) == 64 for s in data["sources"].values())
    assert [m["id"] for m in data["test"]["models"]] == ["M0", "M1", "M2", "M3"]
    assert [m["seeds"] for m in data["test"]["models"]] == [1, 1, 3, 3]
    human = data["human"]
    assert [m["id"] for m in human["models"]] == ["M0", "M1", "M2", "M3"]
    assert all(m["n"] == human["n_images"] == 200 for m in human["models"])
    assert [c["label"] for c in human["contrasts"] if c["primary"]] == ["M3 − M2"]
    for contrast in human["contrasts"]:
        for metric in contrast["metrics"].values():
            low, high = metric["ci95"]
            assert low <= metric["delta"] <= high
    pairs = data["pairs"]
    assert pairs["chosen"] + pairs["rejected"] + pairs["tie"] == pairs["n"]
    assert pairs["wilson95"][0] < pairs["chosen"] / pairs["n"] < pairs["wilson95"][1]


@pytest.mark.historical
def test_web_final_results_match_locked_sources():
    if not all((ROOT / path).is_file() for path in SOURCES.values()):
        pytest.skip("locked evaluation artifacts are outside Git")
    expected = json.dumps(build_final_results(ROOT), ensure_ascii=False, indent=2) + "\n"
    assert WEB_FILE.read_text("utf-8") == expected
