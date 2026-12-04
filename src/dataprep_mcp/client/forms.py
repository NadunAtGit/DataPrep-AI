"""Show any server's form (elicitation request) in the terminal.

The client does not know in advance what a server will ask. It reads the
JSON schema in the request and builds the questions from it: multi-select
lists, single choices, yes/no, numbers and free text.
"""

from collections.abc import Callable
from typing import Any

Ask = Callable[[str], str]
Say = Callable[[str], None]
CANCEL = ":cancel"


class Declined(Exception):
    """The user chose not to answer the form."""


def _options(prop: dict[str, Any]) -> list[tuple[str, str]]:
    """(value, title) pairs from enum, oneOf or anyOf."""
    for key in ("oneOf", "anyOf"):
        if key in prop:
            return [(o["const"], o.get("title", str(o["const"]))) for o in prop[key]]
    if "enum" in prop:
        titles = prop.get("enumNames") or [str(v) for v in prop["enum"]]
        return list(zip(prop["enum"], titles, strict=False))
    return []


def _choose(options: list[tuple[str, str]], ask: Ask, say: Say, multi: bool) -> Any:
    for number, (_, title) in enumerate(options, start=1):
        say(f"    {number}. {title}")
    hint = "numbers like 1,3, 'all' or 'none'" if multi else "a number"
    while True:
        answer = ask(f"  Choose ({hint}, or {CANCEL}): ").strip().lower()
        if answer == CANCEL:
            raise Declined
        if multi and answer in ("all", "none"):
            return [v for v, _ in options] if answer == "all" else []
        picked = [int(n) for n in answer.replace(" ", "").split(",") if n.isdigit()]
        if picked and all(1 <= n <= len(options) for n in picked) and (multi or len(picked) == 1):
            values = [options[n - 1][0] for n in picked]
            return values if multi else values[0]
        say("  Please enter valid option numbers.")


def _field(name: str, prop: dict[str, Any], required: bool, ask: Ask, say: Say) -> Any:
    title = prop.get("title", name)
    say(f"  {title}" + (f": {prop['description']}" if prop.get("description") else ""))
    kind = prop.get("type")

    if kind == "array":
        return _choose(_options(prop.get("items", {})), ask, say, multi=True)
    options = _options(prop)
    if options:
        return _choose(options, ask, say, multi=False)

    while True:
        raw = ask(f"  {'(required) ' if required else ''}> ").strip()
        if raw == CANCEL:
            raise Declined
        if not raw and not required:
            return prop.get("default")
        try:
            if kind == "boolean":
                if raw.lower() not in ("y", "yes", "n", "no", "true", "false"):
                    raise ValueError
                return raw.lower() in ("y", "yes", "true")
            if kind == "integer":
                return int(raw)
            if kind == "number":
                return float(raw)
            if raw:
                return raw
        except ValueError:
            pass
        say(f"  Please enter a valid {kind or 'value'}.")


def fill_form(message: str, schema: dict[str, Any], ask: Ask = input, say: Say = print
              ) -> dict[str, Any] | None:
    """Ask every question in the schema. Returns the answers, or None if declined."""
    say("\n" + "=" * 70 + "\nTHE SERVER IS ASKING FOR YOUR INPUT\n" + "=" * 70)
    say(message)
    required = set(schema.get("required", []))
    answers: dict[str, Any] = {}
    try:
        for name, prop in schema.get("properties", {}).items():
            answers[name] = _field(name, prop, name in required, ask, say)
    except Declined:
        say("  Declined.")
        return None
    return answers