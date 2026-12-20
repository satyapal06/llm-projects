
import pytest

from agent.quality_policy import (
    REQUIRED_CHECKS,
    derive_quality_status
)


@pytest.mark.parametrize(
    "records,checks,severities,expected",
    [
        (8, REQUIRED_CHECKS, [], "PASS"),
        (8, REQUIRED_CHECKS, ["HIGH"], "FAIL"),
        (8, REQUIRED_CHECKS, ["CRITICAL"], "FAIL"),
        (8, REQUIRED_CHECKS, ["MEDIUM"], "WARNING"),
        (8, [], [], "UNKNOWN"),
        (8, [], ["HIGH"], "FAIL"),
        (0, REQUIRED_CHECKS, [], "UNKNOWN")
    ]
)
def test_quality_status(
    records,
    checks,
    severities,
    expected
):

    assert derive_quality_status(
        records,
        checks,
        severities
    ) == expected
