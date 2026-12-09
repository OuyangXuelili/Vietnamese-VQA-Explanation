import copy
from pathlib import Path

import pytest
import yaml

from vqa_explanation.training.preference_data import (
    load_config,
    reference_targets,
    validate_study_arm,
)

ROOT = Path(__file__).resolve().parents[2]


def study(name):
    return yaml.safe_load((ROOT / f"configs/experiments/{name}.yaml").read_text("utf-8"))


def test_reference_sft_changes_only_the_target_source():
    chosen = load_config(ROOT / "configs/training/sft_chosen_full.yaml")
    path = ROOT / "configs/training/sft_reference.yaml"
    cfg = load_config(path)
    assert cfg == {**chosen, "experiment_id": "M2_SFT_REFERENCE", "target_source": "reference"}
    comparison = validate_study_arm(
        path, ROOT / "configs/experiments/preference_study_reference.yaml")
    assert comparison["arm"] == "m2"
    expected = copy.deepcopy(study("preference_study_v2"))
    expected.update(declared_on="2026-12-08", planned_seeds=[42],
                    ablation="reference_explanation_sft")
    expected["training"]["m2_config"] = "configs/training/sft_reference.yaml"
    assert study("preference_study_reference") == expected


def test_reference_target_requires_the_reference_experiment_id(tmp_path):
    text = (ROOT / "configs/training/sft_reference.yaml").read_text("utf-8")
    bad = tmp_path / "bad.yaml"
    bad.write_text(text.replace("M2_SFT_REFERENCE", "M2_SFT_CHOSEN"), "utf-8")
    with pytest.raises(ValueError, match="batch 1 x 8"):
        load_config(bad)
    bad.write_text(text.replace("target_source: reference", "target_source: teacher"), "utf-8")
    with pytest.raises(ValueError, match="target_source"):
        load_config(bad)


@pytest.mark.parametrize("seed", [43, 44])
@pytest.mark.parametrize("name", ["sft_chosen", "dpo"])
def test_lr5e6_replication_changes_only_learning_rate(name, seed):
    baseline = load_config(ROOT / f"configs/training/{name}_seed{seed}.yaml")
    path = ROOT / f"configs/training/{name}_seed{seed}_lr5e6.yaml"
    assert load_config(path) == {**baseline, "learning_rate": 5e-6}
    comparison = validate_study_arm(
        path, ROOT / f"configs/experiments/preference_study_seed{seed}_lr5e6.yaml")
    assert comparison["matched_fields"]["learning_rate"] == 5e-6
    expected = copy.deepcopy(study(f"preference_study_seed{seed}"))
    expected.update(declared_on="2026-12-08", planned_seeds=[seed],
                    ablation="learning_rate_5e-6")
    expected["training"].update(
        learning_rate=5e-6,
        m2_config=f"configs/training/sft_chosen_seed{seed}_lr5e6.yaml",
        m3_config=f"configs/training/dpo_seed{seed}_lr5e6.yaml")
    assert study(f"preference_study_seed{seed}_lr5e6") == expected


def test_reference_targets_keep_question_and_image_but_use_dataset_text():
    chosen = [{"question_id": "1", "image_id": "7", "question": "Q?", "answer": "a",
               "explanations": ["chosen text"], "split": "train", "pair_id": "p1"}]
    canonical = [{"question_id": "1", "image_id": "7", "question": "Q?", "answer": "a",
                  "explanations": ["gốc 1", "gốc 2"], "split": "train"},
                 {"question_id": "1", "image_id": "9", "question": "Q?", "answer": "b",
                  "explanations": ["val"], "split": "validation"}]
    rows = reference_targets(chosen, canonical)
    assert rows == [{**chosen[0], "explanations": ["gốc 1", "gốc 2"]}]
    with pytest.raises(ValueError, match="no matching"):
        reference_targets([{**chosen[0], "image_id": "8"}], canonical)
    with pytest.raises(ValueError, match="incomplete"):
        reference_targets(chosen, [{**canonical[0], "explanations": [""]}])
