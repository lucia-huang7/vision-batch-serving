from collections import Counter

from scripts.replay import stratified_indices, summarize, write_report
from src.drift import categorical_reference, numeric_reference


def test_replay_subset_is_deterministic_and_balanced():
    labels = [label for label in range(101) for _ in range(250)]
    indices = stratified_indices(labels)
    assert len(set(indices)) == 1010
    assert Counter(labels[i] for i in indices) == {label: 10 for label in range(101)}
    assert indices == stratified_indices(labels)
    assert indices != stratified_indices(labels, seed=43)


def test_report_records_measured_values_without_inventing_alerts(tmp_path):
    rows = [{"brightness": i, "sharpness": i, "prediction_confidence": i / 100,
             "predicted_class": "a", "correct": i < 75} for i in range(100)]
    refs = {name: numeric_reference([r[name] for r in rows])
            for name in ("brightness", "sharpness", "prediction_confidence")}
    refs["predicted_class"] = categorical_reference(["a"] * 100, ["a", "b"])
    result = summarize(rows, refs, {"brightness": [1, 98], "sharpness": [1, 98]}, None)
    assert result["top1"] == 0.75
    assert result["out_of_range_any"] == 0.02
    assert all(value == 0 for value in result["psi"].values())
    path = tmp_path / "report.md"
    write_report(path, {"model_version": "1.0.0", "subset_sha256": "test",
                        "scenarios": {"clean": result}})
    assert "75.00%" in path.read_text(encoding="utf-8")
    assert "UNVERIFIED" in path.read_text(encoding="utf-8")
