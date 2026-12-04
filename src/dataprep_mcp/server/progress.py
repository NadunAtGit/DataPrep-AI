"""Long-running operations with progress reporting and cancellation checkpoints.

Each heavy step runs in a worker thread so the server stays responsive. Between
steps we `await` a progress report: that is where cancellation and timeouts take
effect. A step already running in a thread finishes before the cancel lands.
"""

import logging
from pathlib import Path
from typing import Any

import anyio
import pandas as pd
from fastmcp import Context

from dataprep_mcp.engine import loading, outliers, profiling, quality
from dataprep_mcp.server.session import DatasetEntry

logger = logging.getLogger(__name__)


class ProgressReporter:
    """Sends progress notifications. The spec requires progress to only increase."""

    def __init__(self, ctx: Context, total: float) -> None:
        self.ctx = ctx
        self.total = total
        self.done = 0.0

    async def advance(self, message: str, steps: float = 1) -> None:
        self.done = min(self.done + steps, self.total)
        await self.ctx.report_progress(self.done, self.total, message)


def profile_steps(entry: DatasetEntry, columns: list[str] | None) -> int:
    return len(profiling.check_columns(entry.df, columns)) + 1  # columns + summary


def quality_steps(entry: DatasetEntry) -> int:
    return entry.df.shape[1] + 3  # columns + summary + outliers + report


async def load_with_progress(path: Path, ctx: Context) -> pd.DataFrame:
    if path.suffix.lower() != ".csv":
        await ctx.report_progress(0, 1, f"Reading {path.name}")
        df = await anyio.to_thread.run_sync(loading.read_table, path)
        await ctx.report_progress(1, 1, f"Read {path.name}")
        return df

    chunks: list[pd.DataFrame] = []
    last_reported = 0
    reader = loading.iter_csv_chunks(path)
    try:
        while True:
            item = await anyio.to_thread.run_sync(next, reader, None)
            if item is None:
                break
            chunk, bytes_read, total_bytes = item
            chunks.append(chunk)
            if bytes_read > last_reported:  # only report when progress moves forward
                last_reported = bytes_read
                rows = sum(len(c) for c in chunks)
                await ctx.report_progress(bytes_read, total_bytes, f"Read {rows:,} rows")
    finally:
        reader.close()  # closes the file even if we were cancelled
    return await anyio.to_thread.run_sync(loading.combine_chunks, chunks)


async def profile_with_progress(
    entry: DatasetEntry, columns: list[str] | None, reporter: ProgressReporter
) -> dict[str, Any]:
    df = entry.df
    selected = profiling.check_columns(df, columns)  # ValueError on unknown columns

    if not columns and "profile" in entry.cache:
        await reporter.advance("Using cached profile", steps=len(selected) + 1)
        return entry.cache["profile"]

    column_profiles = []
    for i, name in enumerate(selected, start=1):
        column_profiles.append(
            await anyio.to_thread.run_sync(profiling.profile_column, name, df[name], len(df))
        )
        await reporter.advance(f"Profiled column {i}/{len(selected)}: {name}")

    result = await anyio.to_thread.run_sync(profiling.summarize_profile, df, column_profiles)
    await reporter.advance("Checked duplicates and missing cells")

    if not columns:
        entry.cache["profile"] = result
    return result


async def quality_with_progress(
    entry: DatasetEntry, reporter: ProgressReporter
) -> dict[str, Any]:
    if "quality" in entry.cache:
        await reporter.advance("Using cached quality report", steps=reporter.total)
        return entry.cache["quality"]

    profile = await profile_with_progress(entry, None, reporter)
    outlier_results = await anyio.to_thread.run_sync(outliers.detect_outliers, entry.df)
    await reporter.advance("Checked outliers")

    result = await anyio.to_thread.run_sync(
        quality.assess_quality, entry.df, profile, outlier_results
    )
    await reporter.advance("Quality report ready")

    entry.cache["quality"] = result
    return result