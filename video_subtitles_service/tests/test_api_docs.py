"""
video_subtitles_service/tests/test_api_docs.py - docs/api.md against the OpenAPI document (epic 02 T7).

The route, its headers, its fields and its error table are written down twice: in
docs/api.md for people, and in the app's OpenAPI document for machines (the
FastAPI routes, the pydantic models in video_subtitles_service/schemas.py and `REQUEST_BODY` in
video_subtitles_service/main.py). Two copies drift, so this test compares them: every header,
request field, response field and error code in the docs must be in the
document, and the document may not hold one the docs leave out.

The parts of docs/api.md this reads are its tables, under the section titles
named below; a row's subject is the backticked name in its first column.
"""

import re
from collections import Counter
from pathlib import Path

import pytest

import video_subtitles_service.main as main
from video_subtitles_service.schemas import STAGE_IDS

DOC_PATH = Path(__file__).resolve().parents[2] / "docs" / "api.md"
HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
ROW_NAME = re.compile(r"^\|\s*`([^`]+)`\s*\|")
ERROR_CODE = re.compile(r"^`([a-z0-9_]+)`$")
OPERATION = ("post", "/v1/subtitles")


# ----------------------------------------------------------------------
# Reading docs/api.md
# ----------------------------------------------------------------------

def doc_text() -> str:
    return DOC_PATH.read_text(encoding="utf-8")


def section(text: str, title: str):
    """The lines under the first heading titled `title`, up to the next heading of the same or higher level."""
    lines = text.splitlines()
    start = level = None
    for i, line in enumerate(lines):
        match = HEADING.match(line)
        if match and match.group(2).strip() == title:
            start, level = i + 1, len(match.group(1))
        elif start is not None and match and len(match.group(1)) <= level:
            return lines[start:i]
    assert start is not None, f"docs/api.md has no section titled {title!r}"
    return lines[start:]


def table(text: str, title: str):
    """Every data row of the section's table, as lists of cells (header and separator rows are dropped)."""
    rows, separated = [], False
    for line in section(text, title):
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if all(set(cell) <= set("-: ") for cell in cells):
            rows, separated = [], True  # everything before the separator was the header
            continue
        rows.append(cells)
    assert separated, f"docs/api.md section {title!r} has no markdown table"
    assert rows, f"docs/api.md section {title!r} has no table rows"
    return rows


def names_in_first_column(text: str, title: str):
    """The backticked name in the first column of each row of that section's table."""
    names = []
    for line in section(text, title):
        match = ROW_NAME.match(line)
        if match:
            names.append(match.group(1))
    assert names, f"docs/api.md section {title!r} has no rows starting with a backticked name"
    return names


def documented_errors(text: str):
    """(status, code) for each row of the errors table."""
    rows = []
    for cells in table(text, "Errors"):
        code = ERROR_CODE.match(cells[1]) if len(cells) >= 2 else None
        assert len(cells) >= 2 and cells[0].isdigit() and code, (
            f"docs/api.md Errors table has a row that is not a status and a backticked error code: {cells}"
        )
        rows.append((int(cells[0]), code.group(1)))
    return rows


# ----------------------------------------------------------------------
# Reading the OpenAPI document
# ----------------------------------------------------------------------

def compare(documented, actual, what: str) -> None:
    """Fail unless both sides hold exactly the same set, naming what only one side has."""
    documented, actual = set(documented), set(actual)
    test_only = documented - actual
    schema_only = actual - documented
    assert not test_only and not schema_only, (
        f"docs/api.md disagrees with the OpenAPI document on the {what}: "
        f"in the docs but not in the document: {sorted(test_only)}; "
        f"in the document but not in the docs: {sorted(schema_only)}"
    )


def compare_counted(documented, actual, what: str) -> None:
    """compare(), and also fail naming any name the docs list more than once."""
    repeated = sorted(name for name, count in Counter(documented).items() if count > 1)
    assert not repeated, f"docs/api.md lists these {what} more than once: {repeated}"
    compare(documented, actual, what)


def operation(openapi):
    method, path = OPERATION
    return openapi["paths"][path][method]


def schema_name(schema) -> str:
    return schema["$ref"].rsplit("/", 1)[-1]


def response_schema(openapi, status: int) -> str:
    """The model name behind that response's JSON body."""
    return schema_name(operation(openapi)["responses"][str(status)]["content"]["application/json"]["schema"])


def properties(openapi, name: str):
    return openapi["components"]["schemas"][name]["properties"]


@pytest.fixture(scope="module")
def openapi():
    return main.app.openapi()


# ----------------------------------------------------------------------
# The comparisons
# ----------------------------------------------------------------------

def test_every_route_in_the_schema_has_a_section(openapi):
    text = doc_text()
    for path, methods in openapi["paths"].items():
        for method in methods:
            heading = rf"^#+\s+{method.upper()}\s+{re.escape(path)}\s*$"
            assert re.search(heading, text, re.M), f"docs/api.md has no section for {method.upper()} {path}"


def test_request_headers_are_the_schema_header_parameters(openapi):
    documented = [name.lower() for name in names_in_first_column(doc_text(), "Request headers")]
    actual = [p["name"] for p in operation(openapi).get("parameters", []) if p["in"] == "header"]
    compare(documented, [name.lower() for name in actual], "request headers")


def test_request_fields_are_the_schema_multipart_body(openapi):
    rows = table(doc_text(), "Request fields")
    documented = [row[0].strip("`") for row in rows]
    actual = operation(openapi)["requestBody"]["content"]["multipart/form-data"]["schema"]["properties"]
    compare(documented, actual, "request fields")


def test_required_request_fields_are_the_schema_required_fields(openapi):
    rows = table(doc_text(), "Request fields")
    documented = [row[0].strip("`") for row in rows if len(row) > 1 and row[1].lower() in {"yes", "required"}]
    actual = operation(openapi)["requestBody"]["content"]["multipart/form-data"]["schema"].get("required", [])
    compare(documented, actual, "required request fields")


def test_response_fields_are_the_schema_response_properties(openapi):
    documented = names_in_first_column(doc_text(), "Response fields")
    compare(documented, properties(openapi, response_schema(openapi, 200)), "response fields")


def test_cue_fields_are_the_schema_cue_properties(openapi):
    documented = names_in_first_column(doc_text(), "Cue fields")
    compare(documented, properties(openapi, "Cue"), "cue fields")


def test_translation_fields_are_the_schema_translation_properties(openapi):
    documented = names_in_first_column(doc_text(), "Translation fields")
    compare(documented, properties(openapi, "Translation"), "translation fields")


def test_stage_fields_are_the_schema_stage_properties(openapi):
    documented = names_in_first_column(doc_text(), "Stage fields")
    compare(documented, properties(openapi, "Stage"), "stage fields")


def test_error_fields_are_the_schema_error_response_properties(openapi):
    documented = names_in_first_column(doc_text(), "Error fields")
    compare(documented, properties(openapi, response_schema(openapi, 400)), "error fields")


def test_error_codes_are_the_schema_error_enum(openapi):
    documented = [code for _, code in documented_errors(doc_text())]
    actual = properties(openapi, response_schema(openapi, 400))["error"]["enum"]
    compare_counted(documented, actual, "error codes")


def test_error_statuses_are_the_schema_response_codes(openapi):
    documented = {status for status, _ in documented_errors(doc_text())}
    actual = {int(code) for code in operation(openapi)["responses"] if code != "200"}
    compare(documented, actual, "error status codes")


def test_stage_ids_are_the_schema_stage_enum_in_order(openapi):
    documented = names_in_first_column(doc_text(), "Stages")
    actual = properties(openapi, "Stage")["id"]["enum"]
    assert documented == actual == list(STAGE_IDS), (
        "docs/api.md, the OpenAPI schema and video_subtitles_service/schemas.py disagree on the stage ids or their order: "
        f"docs {documented}, schema {actual}, video_subtitles_service/schemas.py {list(STAGE_IDS)}"
    )


# ----------------------------------------------------------------------
# The check is a check: a name the docs invent must fail
# ----------------------------------------------------------------------

def test_a_documented_name_the_schema_does_not_have_is_caught():
    with pytest.raises(AssertionError, match="x-invented"):
        compare(["x-demo-code", "x-invented"], ["x-demo-code"], "request headers")


def test_a_schema_name_the_docs_do_not_have_is_caught():
    with pytest.raises(AssertionError, match="x-model-key"):
        compare(["x-demo-code"], ["x-demo-code", "x-model-key"], "request headers")


ERRORS_DOC = """\
### Errors

| Status | `error` | When |
| --- | --- | --- |
| 400 | `bad_request` | The body is not a valid multipart upload. |
{extra}
| 504 | `stt_timeout` | Speech-to-text did not answer within 120 s. |
"""


def test_a_well_formed_errors_table_is_read():
    assert documented_errors(ERRORS_DOC.format(extra="| 429 | `too_many_jobs` | Busy. |")) == [
        (400, "bad_request"), (429, "too_many_jobs"), (504, "stt_timeout"),
    ]


@pytest.mark.parametrize("row", [
    "| 42x | `too_many_jobs` | Busy. |",
    "| 429 | too_many_jobs | Busy. |",
    "| 429 | `too_many_jobs` (retry) | Busy. |",
    "| `too_many_jobs` |",
])
def test_a_malformed_errors_row_is_caught(row):
    with pytest.raises(AssertionError, match=re.escape(row.split("|")[1].strip())):
        documented_errors(ERRORS_DOC.format(extra=row))


def test_a_duplicated_errors_row_is_caught():
    documented = [code for _, code in documented_errors(ERRORS_DOC.format(extra="| 400 | `bad_request` | Again. |"))]
    with pytest.raises(AssertionError, match="more than once.*bad_request"):
        compare_counted(documented, ["bad_request", "stt_timeout"], "error codes")


def test_the_tables_are_read_from_the_real_document():
    text = doc_text()
    assert names_in_first_column(text, "Request headers") == ["X-Demo-Code", "X-Model-Key", "X-Model-Preset"]
    assert [code for _, code in documented_errors(text)].count("stt_timeout") == 1


def test_used_up_demo_code_wording_is_documented():
    rows = table(doc_text(), "Errors")
    row = next(row for row in rows if len(row) > 1 and row[1] == "`demo_code_used_up`")
    assert row[0] == "401"
    assert "This demo code is used up or expired" in row[2]
