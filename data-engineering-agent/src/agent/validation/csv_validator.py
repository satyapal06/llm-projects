
import csv
import io
from pathlib import Path


class CSVValidationError(ValueError):
    pass


def read_validated_csv(path: Path) -> str:

    if not path.is_file():
        raise FileNotFoundError(
            f"Customer dataset not found: {path}"
        )

    try:
        content = path.read_text(
            encoding="utf-8-sig"
        )
    except UnicodeDecodeError:
        raise CSVValidationError(
            "Invalid CSV encoding"
        ) from None

    reader = csv.reader(
        io.StringIO(content, newline=""),
        strict=True
    )

    try:

        header = next(reader, None)

        if not header:
            raise CSVValidationError(
                "CSV file is empty"
            )

        if any(not column.strip()
               for column in header):
            raise CSVValidationError(
                "Empty column name detected"
            )

        normalized = [
            column.strip()
            for column in header
        ]

        if len(normalized) != len(set(normalized)):
            raise CSVValidationError(
                "Duplicate column names detected"
            )

        if header != normalized:
            raise CSVValidationError(
                "Column names contain surrounding whitespace"
            )

        expected_columns = len(header)

        for row in reader:

            if not row:
                continue

            if len(row) != expected_columns:
                raise CSVValidationError(
                    f"Invalid record ending on line "
                    f"{reader.line_num}: expected "
                    f"{expected_columns} fields, "
                    f"found {len(row)}"
                )

    except csv.Error:
        raise CSVValidationError(
            f"Malformed CSV near line {reader.line_num}"
        ) from None

    return content