from fastmcp import Client

from dataprep_mcp.server.app import mcp
from dataprep_mcp.server.session import store


class Recorder:
    """Collects progress notifications sent by the server."""

    def __init__(self) -> None:
        self.events: list[tuple[float, float | None, str | None]] = []

    async def __call__(self, progress: float, total: float | None, message: str | None) -> None:
        self.events.append((progress, total, message))


async def _load(client, path) -> str:
    result = await client.call_tool("load_dataset", {"path": str(path)})
    return result.structured_content["dataset_id"]


async def test_load_reports_byte_progress(messy_csv):
    recorder = Recorder()
    async with Client(mcp) as client:
        await client.call_tool("load_dataset", {"path": str(messy_csv)}, progress_handler=recorder)

    assert recorder.events, "no progress notifications received"
    progress, total, _ = recorder.events[-1]
    assert total == messy_csv.stat().st_size
    assert progress == total


async def test_profile_progress_only_goes_up(messy_csv):
    recorder = Recorder()
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        await client.call_tool(
            "profile_dataset", {"dataset_id": dataset_id}, progress_handler=recorder
        )

    values = [progress for progress, _, _ in recorder.events]
    assert values == sorted(values)
    assert len(recorder.events) == 7  # 6 columns + summary
    assert recorder.events[-1][0] == recorder.events[-1][1] == 7


async def test_quality_is_cached_after_first_call(messy_csv):
    first, second = Recorder(), Recorder()
    async with Client(mcp) as client:
        dataset_id = await _load(client, messy_csv)
        await client.call_tool("assess_quality", {"dataset_id": dataset_id}, progress_handler=first)
        await client.call_tool("assess_quality", {"dataset_id": dataset_id}, progress_handler=second)

    assert "quality" in store.get(dataset_id).cache
    assert len(first.events) == 9  # 6 columns + summary + outliers + report
    assert len(second.events) == 1
    assert "cached" in second.events[0][2]