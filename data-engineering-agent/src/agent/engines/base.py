from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class DataQualityEngine(Protocol):
    def run_check(self, check_name: str) -> dict[str, Any]: ...

    def metadata(self) -> dict[str, Any]: ...
