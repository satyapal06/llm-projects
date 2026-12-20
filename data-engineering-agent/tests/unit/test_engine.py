from agent.engines.base import DataQualityEngine
from agent.tools.data_quality_tools import PandasDataQualityEngine


def test_pandas_implements_engine_contract(dataset):

    engine = PandasDataQualityEngine(path=dataset)

    assert isinstance(engine, DataQualityEngine)

    result = engine.run_check("inspect_schema")

    assert result["row_count"] == 8


def test_engine_metadata(dataset):

    engine = PandasDataQualityEngine(path=dataset)

    metadata = engine.metadata()

    assert metadata["row_count"] == 8

    assert "customer_id" in metadata["columns"]
