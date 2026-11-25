"""Create a bounded, reproducible training sample from the public Amazon data.

The source ZIP is intentionally not committed. Download details and label rules
are documented in ``ml/data/README.md``.
"""

import argparse
import re
import zipfile
from pathlib import Path

import pandas as pd


SOURCE_CSV_NAME = "public_reviews_dataset_cleaned.csv"
REQUIRED_COLUMNS = [
    "asin",
    "review_id",
    "review_text",
    "review_rating",
    "fake_review_product",
    "reviewer_labeled_fake",
    "reviewer_labeled_honest",
]


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def build_sample(source_zip: Path, output_csv: Path, rows_per_class: int) -> None:
    selected = []

    with zipfile.ZipFile(source_zip) as archive:
        if SOURCE_CSV_NAME not in archive.namelist():
            raise ValueError(f"{SOURCE_CSV_NAME} not found inside source ZIP.")

        with archive.open(SOURCE_CSV_NAME) as source:
            for chunk in pd.read_csv(
                source,
                usecols=REQUIRED_COLUMNS,
                chunksize=100_000,
                low_memory=False,
            ):
                for column in REQUIRED_COLUMNS[3:]:
                    chunk[column] = pd.to_numeric(chunk[column], errors="coerce")

                chunk["review_text"] = chunk["review_text"].fillna("").astype(str)
                has_text = chunk["review_text"].str.strip().str.len().ge(20)

                strict_suspicious = (
                    has_text
                    & chunk["fake_review_product"].eq(1)
                    & chunk["reviewer_labeled_fake"].eq(1)
                    & chunk["review_rating"].ge(4)
                )
                strict_genuine = (
                    has_text
                    & chunk["fake_review_product"].eq(0)
                    & chunk["reviewer_labeled_honest"].eq(1)
                )

                suspicious_rows = chunk.loc[strict_suspicious].copy()
                suspicious_rows["label"] = 1
                genuine_rows = chunk.loc[strict_genuine].copy()
                genuine_rows["label"] = 0
                selected.extend([suspicious_rows, genuine_rows])

    data = pd.concat(selected, ignore_index=True)
    data["normalized_text"] = data["review_text"].map(normalize_text)
    data = data.drop_duplicates(subset="normalized_text")

    sampled = []
    for label in (0, 1):
        label_rows = data[data["label"] == label]
        if len(label_rows) < rows_per_class:
            raise ValueError(
                f"Only {len(label_rows)} rows available for label {label}; "
                f"requested {rows_per_class}."
            )
        sampled.append(label_rows.sample(n=rows_per_class, random_state=42))

    output = pd.concat(sampled, ignore_index=True).sample(frac=1, random_state=42)
    output = output[
        ["asin", "review_id", "review_text", "review_rating", "label"]
    ]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_csv, index=False)

    print(f"Saved {len(output)} rows to {output_csv}")
    print(output["label"].value_counts().sort_index().to_dict())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-zip", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "review_training_sample.csv",
    )
    parser.add_argument("--rows-per-class", type=int, default=7_500)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    build_sample(
        arguments.source_zip.resolve(),
        arguments.output.resolve(),
        arguments.rows_per_class,
    )
