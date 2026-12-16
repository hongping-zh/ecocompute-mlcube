"""Parity between the two built-in schema checkers.

The container's stdlib fallback (entrypoint._check_against_schema) and the
standalone validator's (tools/validate._builtin_schema_errors) are separate
copies because the image and tools/ have no shared import path. These tests
fail if either copy drifts from the other or from jsonschema.
"""
import copy
import importlib.util
import json
import sys
from pathlib import Path

import jsonschema
import pytest

REPO = Path(__file__).resolve().parent.parent
SCHEMA = json.loads((REPO / "schema" / "energy.schema.json").read_text())
FIXTURE = json.loads(
    (REPO / "tests" / "fixtures" / "conformant-v1.1.json").read_text())

sys.path.insert(0, str(REPO / "tools"))
import validate  # noqa: E402

_spec = importlib.util.spec_from_file_location("ecc_entrypoint_parity",
                                               REPO / "entrypoint.py")
ecc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ecc)


def _mutations():
    def base():
        return copy.deepcopy(FIXTURE)

    cases = {}
    r = base(); r.pop("schema_version"); cases["required"] = r
    r = base(); r["schema_version"] = "ecocompute-energy/9.9"; cases["enum"] = r
    r = base(); r["benchmark"] = "not-the-methodology"; cases["const"] = r
    r = base(); r["system_under_test"]["accelerator_count"] = 0
    cases["minimum"] = r
    r = base(); r["system_under_test"]["accelerator_count"] = True
    cases["bool-is-not-number"] = r
    r = base(); r["workload"]["precision"] = "FP32"; cases["nested-enum"] = r
    r = base(); r["power_trace"]["files"][0]["sha256"] = "A" * 64
    cases["pattern"] = r
    r = base(); r["provenance"]["code_commit"] = ""; cases["minLength"] = r
    r = base(); del r["software"]; cases["if-then"] = r
    r = base(); r["software"]["packages"]["torch"] = 1
    cases["additionalProperties-schema"] = r
    r = base(); r["power_trace"]["files"][0]["samples"] = -1
    cases["items-minimum"] = r
    r = base(); r["results"]["basis"] = "measured"
    r["measurement"]["method"] = "nvml"; cases["valid-baseline"] = r
    return cases


def test_checker_keyword_tables_stay_in_sync():
    assert ecc._BUILTIN_ASSERTION_KEYWORDS == validate._BUILTIN_ASSERTION_KEYWORDS
    assert ecc._BUILTIN_ANNOTATION_KEYWORDS == validate._BUILTIN_ANNOTATION_KEYWORDS
    assert ecc._JSON_TYPES == validate._JSON_TYPES


@pytest.mark.parametrize("name", sorted(_mutations()))
def test_checkers_return_identical_errors_on_fixture_mutations(name):
    report = _mutations()[name]
    a = ecc._check_against_schema(report, SCHEMA)
    b = validate._builtin_schema_errors(report, SCHEMA)
    assert a == b, (name, a, b)
    if name != "valid-baseline":
        assert a, name
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(report, SCHEMA)
    else:
        assert a == []
        jsonschema.validate(report, SCHEMA)


def test_checkers_agree_on_each_supported_keyword_schema():
    schemas = [
        ({"type": "integer"}, 3),
        ({"type": "integer"}, True),
        ({"const": 1}, True),
        ({"enum": [1, 2]}, 1.0),
        ({"minimum": 2}, 1.5),
        ({"pattern": "^[a-f]+$"}, "ABC"),
        ({"minLength": 3}, "ab"),
        ({"required": ["a"]}, {}),
        ({"properties": {"a": {"type": "string"}}}, {"a": 1}),
        ({"additionalProperties": False}, {"a": 1}),
        ({"additionalProperties": {"type": "string"}}, {"a": 1}),
        ({"items": {"type": "string"}}, ["a", 1]),
        ({"allOf": [{"type": "object"}, {"required": ["a"]}]}, {}),
        ({"if": {"required": ["a"]}, "then": {"required": ["b"]},
          "else": {"required": ["c"]}}, {"a": 1}),
        ({"if": {"required": ["a"]}, "then": {"required": ["b"]},
          "else": {"required": ["c"]}}, {}),
        ({"type": "object", "properties": {"x": {"oneOf": [{"type": "string"}]}}},
         {"x": "y"}),
    ]
    for schema, node in schemas:
        assert ecc._check_against_schema(node, schema) == \
            validate._builtin_schema_errors(node, schema), (schema, node)


def test_checkers_accept_only_annotation_keywords():
    schema = {"$schema": "http://json-schema.org/draft-07/schema#",
              "title": "t", "description": "d", "default": {}, "examples": [],
              "$id": "x", "$comment": "c", "type": "object"}
    assert ecc._check_against_schema({}, schema) == []
    assert validate._builtin_schema_errors({}, schema) == []
