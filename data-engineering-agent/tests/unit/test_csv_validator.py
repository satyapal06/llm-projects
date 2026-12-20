
import pytest

from agent.tools.data_quality_tools import (
    read_customer_data
)

from agent.validation.csv_validator import (
    CSVValidationError
)


@pytest.mark.parametrize(
    "content",
    [
        "id,name\n1,A,extra\n",
        "id,name\n1\n",
        "id,id\n1,2\n",
        "id,\n1,A\n",
        'id,name\n1,"unclosed\n'
    ]
)
def test_invalid_csv_is_rejected(
    tmp_path,
    content
):

    path = tmp_path / "invalid.csv"
    path.write_text(content)

    with pytest.raises(CSVValidationError):
        read_customer_data(path)


def test_valid_csv(tmp_path):

    path = tmp_path / "valid.csv"

    path.write_text(
        "customer_id,name\n001,A\n"
    )

    df = read_customer_data(path)

    assert len(df) == 1
    assert df["customer_id"].iloc[0] == "001"


def test_literal_na_identifier_is_preserved(tmp_path):

    path = tmp_path / "valid.csv"

    path.write_text(
        "customer_id,name\nNA,A\n"
    )

    df = read_customer_data(path)

    assert df["customer_id"].iloc[0] == "NA"