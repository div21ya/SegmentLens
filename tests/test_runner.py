import csv

from segmentlens.io import read_predictions
from segmentlens.runner import train_and_export


def test_runner_exports_paired_predictions(tmp_path) -> None:
    source = tmp_path / "customers.csv"
    with source.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "channel", "age", "outcome"])
        writer.writeheader()
        for index in range(40):
            writer.writerow({"id": index, "channel": "web" if index % 2 else "email", "age": 20 + index,
                             "outcome": "yes" if index % 3 else "no"})
    output = tmp_path / "paired.csv"
    run = train_and_export(source, output, "outcome", candidate_name="random_forest", id_column="id",
                           segment_column="channel", test_fraction=0.25)
    rows, _ = read_predictions(output)
    assert run.test_rows == len(rows) == 10
    assert all(row.confidence is not None and 0 <= row.confidence <= 1 for row in rows)
