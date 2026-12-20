
from agent.tools.data_quality_tools import (
    profile_dataset
)


def test_sensitive_numeric_column_is_suppressed(dataset):

    dataset.write_text(
        "customer_id,age,salary\n"
        "1,30,100000\n"
        "2,31,120000\n"
        "3,32,150000\n"
        "4,33,160000\n"
        "5,34,200000\n"
    )

    result = profile_dataset.invoke({})

    assert "age" in result["numeric_summary"]

    assert "salary" not in result["numeric_summary"]
    assert "salary" in result["suppressed_columns"]


def test_small_dataset_statistics_suppressed(dataset):

    dataset.write_text(
        "customer_id,age\n"
        "1,35\n"
    )

    result = profile_dataset.invoke({})

    assert result["numeric_summary"] == {}
    assert "age" in result["suppressed_columns"]
