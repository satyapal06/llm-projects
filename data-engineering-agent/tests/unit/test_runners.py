from agent import runners


def test_run_tools_prints_all_checks(capsys):
    runners.run_tools()

    output = capsys.readouterr().out

    for title in (
        "SCHEMA",
        "MISSING VALUES",
        "DUPLICATES",
        "DATASET PROFILE",
        "INVALID EMAILS",
        "BUSINESS RULES",
    ):
        assert title in output