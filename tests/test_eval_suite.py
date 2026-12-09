from pathlib import Path

from scripts.run_eval import run_evaluation


def test_golden_25_case_evaluation_suite():
    dataset = Path(__file__).resolve().parent.parent / "evals" / "golden_dataset.json"
    summary = run_evaluation(dataset_path=dataset)

    assert summary["total_cases"] == 25
    assert summary["schema_validity_rate"] == 1.0
    assert summary["citation_grounding_rate"] == 1.0
    assert summary["precision"] >= 0.90, f"Low precision: {summary}"
    assert summary["recall"] >= 0.90, f"Low recall: {summary}"
    assert summary["clean_query_specificity"] == 1.0, f"False positives on clean queries: {summary}"
