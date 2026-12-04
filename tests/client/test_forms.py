from dataprep_mcp.client.forms import fill_form


def _run(schema, answers, message="Please answer"):
    replies = iter(answers)
    output: list[str] = []
    result = fill_form(message, schema, ask=lambda _: next(replies), say=output.append)
    return result, output


MULTI = {"type": "object", "required": ["value"], "properties": {"value": {
    "type": "array", "title": "Pick",
    "items": {"anyOf": [{"const": "a", "title": "Option A"}, {"const": "b", "title": "Option B"}]},
}}}


def test_multi_select_by_number_all_and_none():
    assert _run(MULTI, ["2"])[0] == {"value": ["b"]}
    assert _run(MULTI, ["all"])[0] == {"value": ["a", "b"]}
    assert _run(MULTI, ["none"])[0] == {"value": []}


def test_invalid_choice_is_asked_again():
    result, output = _run(MULTI, ["7", "1"])
    assert result == {"value": ["a"]}
    assert any("valid option" in line for line in output)


def test_single_choice_boolean_and_numbers():
    schema = {"type": "object", "properties": {
        "size": {"type": "string", "oneOf": [{"const": "s", "title": "Small"},
                                             {"const": "l", "title": "Large"}]},
        "ok": {"type": "boolean"},
        "count": {"type": "integer"},
    }}
    result, _ = _run(schema, ["2", "y", "abc", "3"])  # "abc" is rejected for an integer
    assert result == {"size": "l", "ok": True, "count": 3}


def test_cancel_declines_the_whole_form():
    assert _run(MULTI, [":cancel"])[0] is None


def test_the_server_message_is_shown():
    _, output = _run(MULTI, ["1"], message="Approve cleaning?")
    assert "Approve cleaning?" in output