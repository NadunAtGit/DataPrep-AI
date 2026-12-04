import pytest
from fastmcp import FastMCP

from dataprep_mcp.client.hub import Hub, make_client
from dataprep_mcp.server.app import mcp as dataprep_server


def notes_server() -> FastMCP:
    """A second, unrelated server, to show the hub combining servers."""
    notes = FastMCP("notes", instructions="Stores short notes.")
    saved: list[str] = []

    @notes.tool(annotations={"readOnlyHint": False})
    def add_note(text: str) -> str:
        """Save a note."""
        saved.append(text)
        return f"Saved note {len(saved)}."

    return notes


class FakeForm:
    """Plays the user filling in server forms."""

    def __init__(self, answers=None) -> None:
        self.answers = answers  # None = decline
        self.seen: list[tuple[str, dict]] = []

    async def __call__(self, message, schema):
        self.seen.append((message, schema))
        return self.answers


@pytest.fixture
def make_hub():
    def make(form=None) -> Hub:
        form = form or FakeForm()
        return Hub({
            "dataprep": make_client(dataprep_server, "dataprep", form),
            "notes": make_client(notes_server(), "notes", form),
        })
    return make


@pytest.fixture
def fake_form():
    return FakeForm