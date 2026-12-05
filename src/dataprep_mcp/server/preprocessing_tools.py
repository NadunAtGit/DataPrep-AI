"""Tools for choosing a target and applying user-approved preprocessing."""

import asyncio
import json
import logging
from typing import Annotated

import anyio
import mcp_types
from fastmcp import Context, FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field

from dataprep_mcp.engine import preprocessing
from dataprep_mcp.schemas.preprocessing import (
    ApplyResult,
    CleaningOperation,
    PreprocessingPlan,
    TargetAnalysis,
)
from dataprep_mcp.server import approval, views
from dataprep_mcp.server.session import DatasetEntry, store
from dataprep_mcp.server.tools import ANALYSIS_TIMEOUT_SECONDS, READ_ONLY, DatasetIdArg

logger = logging.getLogger(__name__)

ColumnArg = Annotated[str, Field(description="Column name")]

# apply_preprocessing creates a new dataset version. It never edits or deletes
# the source, so it is not destructive, but calling it twice makes two versions.
CREATES_VERSION = {
    "readOnlyHint": False,
    "destructiveHint": False,
    "idempotentHint": False,
    "openWorldHint": False,
}

LABELS = {
    "drop_duplicates": "Remove duplicate rows",
    "drop_column": "Drop column '{column}'",
    "normalize_labels": "Normalise labels in '{column}'",
    "convert_datetime": "Convert '{column}' to dates",
    "convert_numeric": "Convert '{column}' to numbers",
    "drop_rows_missing_target": "Drop rows with no '{column}' value",
}

FILL_OPTION = "fill"
FillValueArg = Annotated[
    bool | float | str,
    Field(description="Value for the empty cells: a number for numeric columns, "
          "an ISO date for date columns, true/false, or text"),
]


def _get_entry(dataset_id: str) -> DatasetEntry:
    try:
        return store.get(dataset_id)
    except KeyError as exc:
        raise ToolError(str(exc)) from exc


def _label(op: CleaningOperation) -> str:
    return LABELS[op.op].format(column=op.columns[0] if op.columns else "")


def _check_ids(ids: list[str], available: dict[str, CleaningOperation]) -> None:
    unknown = [i for i in ids if i not in available]
    if unknown:
        raise ToolError(
            f"Unknown operation ids: {unknown}. Available ids: {list(available)}. "
            "Call recommend_preprocessing to see them."
        )


def _form_message(entry: DatasetEntry, ops: dict[str, CleaningOperation]) -> str:
    lines = [f"- {_label(op)}: {op.reason}" for op in ops.values()]
    return (
        f"Approve cleaning for {entry.path.name} ({entry.dataset_id}, {len(entry.df):,} rows).\n"
        "Tick the operations to apply. The original is kept; approved operations "
        "create a new version.\n\n" + "\n".join(lines)
    )


def register_preprocessing_tools(mcp: FastMCP) -> None:
    @mcp.tool(annotations=READ_ONLY)
    def analyze_target(dataset_id: DatasetIdArg, column: ColumnArg) -> TargetAnalysis:
        """Analyse a candidate target column: suggested ML task, class balance and warnings.

        Use this to help the user choose what to predict. It changes nothing.
        """
        try:
            return views.target_analysis(_get_entry(dataset_id), column)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(annotations={**CREATES_VERSION, "idempotentHint": True})
    def set_target(dataset_id: DatasetIdArg, column: ColumnArg) -> TargetAnalysis:
        """Record the column the user wants to predict.

        Only call this after the user has chosen the target. The target is never
        dropped by preprocessing, and rows missing it can be removed.
        """
        entry = _get_entry(dataset_id)
        try:
            result = views.target_analysis(entry, column)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        entry.target = column
        logger.info("Target for %s set to %s", dataset_id, column)
        return result

    @mcp.tool(annotations=READ_ONLY, timeout=ANALYSIS_TIMEOUT_SECONDS)
    async def recommend_preprocessing(dataset_id: DatasetIdArg) -> PreprocessingPlan:
        """Recommend preprocessing based on the quality report and the target, if set.

        Returns cleaning operations (apply now, with user approval) and model
        pipeline steps (fitted on training data later, to avoid data leakage).
        """
        entry = _get_entry(dataset_id)
        return await anyio.to_thread.run_sync(views.preprocessing_plan, entry)

    @mcp.tool(annotations=CREATES_VERSION, timeout=ANALYSIS_TIMEOUT_SECONDS)
    async def apply_preprocessing(
        dataset_id: DatasetIdArg,
        ctx: Context,
        operation_ids: Annotated[
            list[str] | None,
            Field(description="Operation ids to offer for approval. Omit to offer all."),
        ] = None,
        confirmed_operation_ids: Annotated[
            list[str] | None,
            Field(
                description="Only for clients that cannot show approval forms: the ids the "
                "user explicitly approved in the conversation. Ignored when the client "
                "can show a form, because the user then approves in the form."
            ),
        ] = None,
    ) -> ApplyResult | mcp_types.InputRequiredResult:
        """Apply cleaning operations after the user approves them. Creates a new version.

        The user sees an approval form listing each operation and ticks the ones
        to apply. Nothing is changed without that approval, and the source
        dataset is never modified.
        """
        entry = _get_entry(dataset_id)
        plan = await anyio.to_thread.run_sync(views.preprocessing_plan, entry)
        available = {op.id: op for op in plan.cleaning}
        if operation_ids:
            _check_ids(operation_ids, available)
            candidates = {i: available[i] for i in operation_ids}
        else:
            candidates = available
        if not candidates:
            raise ToolError("There are no cleaning operations to apply for this dataset.")

        if approval.client_supports_forms(ctx):
            state = json.dumps({"dataset_id": dataset_id, "operations": list(candidates)})
            options = {i: _label(op) for i, op in candidates.items()}
            decision = await approval.request_approval(
                ctx, _form_message(entry, candidates), options, state
            )
            if isinstance(decision, mcp_types.InputRequiredResult):
                return decision  # the client shows the form and calls us again
        elif confirmed_operation_ids is not None:
            _check_ids(confirmed_operation_ids, candidates)
            decision = approval.Decision(
                "approved",
                "confirmed_in_conversation",
                [i for i in candidates if i in confirmed_operation_ids],
            )
        else:
            listing = "; ".join(f"{i} ({_label(op)})" for i, op in candidates.items())
            raise ToolError(
                "This client cannot show an approval form. Show the user these operations "
                f"and ask which to apply: {listing}. Only after the user answers, call "
                "apply_preprocessing again with confirmed_operation_ids set to exactly "
                "the ids they approved."
            )

        not_approved = [i for i in candidates if i not in decision.approved]
        if decision.status != "approved" or not decision.approved:
            status = decision.status if decision.status != "approved" else "nothing_approved"
            return ApplyResult(
                status=status,
                source_dataset_id=dataset_id,
                not_approved=not_approved,
                approval_method=decision.method,
                message="Nothing was changed: no operations were approved.",
            )

        try:
            operations = [candidates[i].model_dump() for i in decision.approved]
            new_df, steps = await anyio.to_thread.run_sync(
                preprocessing.apply_operations, entry.df, operations
            )
            before = await anyio.to_thread.run_sync(preprocessing.quick_stats, entry.df)
            after = await anyio.to_thread.run_sync(preprocessing.quick_stats, new_df)
        except asyncio.CancelledError:
            logger.info("apply_preprocessing was cancelled for %s", dataset_id)
            raise

        new_entry = store.add_version(entry, new_df, steps)
        logger.info("Created %s (version %s) from %s", new_entry.dataset_id,
                    new_entry.version, dataset_id)
        return ApplyResult(
            status="applied",
            source_dataset_id=dataset_id,
            new_dataset_id=new_entry.dataset_id,
            approved=decision.approved,
            not_approved=not_approved,
            steps=steps,
            before=before,
            after=after,
            approval_method=decision.method,
            message=(
                f"Created {new_entry.dataset_id} (version {new_entry.version}) from "
                f"{dataset_id}, which is unchanged. Use {new_entry.dataset_id} from now on."
            ),
            resources=views.resource_uris(new_entry.dataset_id),
        )

    @mcp.tool(annotations=CREATES_VERSION, timeout=ANALYSIS_TIMEOUT_SECONDS)
    async def fill_missing(
        dataset_id: DatasetIdArg,
        column: ColumnArg,
        value: FillValueArg,
        reason: Annotated[
            str,
            Field(description="Why this value is right, shown to the user, e.g. "
                  "'no reviews yet, so the rate is 0'"),
        ],
        ctx: Context,
        confirmed: Annotated[
            bool,
            Field(description="Only for clients that cannot show approval forms: true "
                  "after the user explicitly approved this exact fill in the conversation. "
                  "Ignored when the client can show a form."),
        ] = False,
    ) -> ApplyResult | mcp_types.InputRequiredResult:
        """Fill the empty cells of one column with a fixed value, after the user approves.

        Use it when an empty cell has a known meaning, e.g. 'never reviewed' means 0
        reviews. For a typical value (median, mode) use the model pipeline instead,
        which learns it from training data only. Creates a new version; the
        source dataset is never modified.
        """
        entry = _get_entry(dataset_id)
        try:
            new_df, step = await anyio.to_thread.run_sync(
                preprocessing.fill_missing, entry.df, column, value, reason
            )
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        shown = step["details"]["value"]
        label = f"Fill {step['details']['filled']:,} empty values in '{column}' with {shown!r}"
        step_id = step["id"]

        if approval.client_supports_forms(ctx):
            state = json.dumps(
                {"dataset_id": dataset_id, "fill": column, "value": shown}, default=str
            )
            message = (
                f"Approve a change to {entry.path.name} ({dataset_id}).\n\n"
                f"{label}.\nReason: {reason}\n\n"
                "Tick the box to apply it. The original is kept; this creates a new version."
            )
            decision = await approval.request_approval(ctx, message, {FILL_OPTION: label}, state)
            if isinstance(decision, mcp_types.InputRequiredResult):
                return decision
            approved = decision.status == "approved" and FILL_OPTION in decision.approved
            method = decision.method
            status = decision.status if decision.status != "approved" else "nothing_approved"
        elif confirmed:
            approved, method, status = True, "confirmed_in_conversation", "approved"
        else:
            raise ToolError(
                f"This client cannot show an approval form. Ask the user: \"{label}? "
                f"Reason: {reason}\" Only if they agree, call fill_missing again with the "
                "same arguments and confirmed=true."
            )

        if not approved:
            return ApplyResult(
                status=status,
                source_dataset_id=dataset_id,
                not_approved=[step_id],
                approval_method=method,
                message="Nothing was changed: the fill was not approved.",
            )

        before = await anyio.to_thread.run_sync(preprocessing.quick_stats, entry.df)
        after = await anyio.to_thread.run_sync(preprocessing.quick_stats, new_df)
        new_entry = store.add_version(entry, new_df, [step])
        logger.info("Filled %s in %s, created %s", column, dataset_id, new_entry.dataset_id)
        return ApplyResult(
            status="applied",
            source_dataset_id=dataset_id,
            new_dataset_id=new_entry.dataset_id,
            approved=[step_id],
            steps=[step],
            before=before,
            after=after,
            approval_method=method,
            message=(
                f"{label}. Created {new_entry.dataset_id} (version {new_entry.version}) from "
                f"{dataset_id}, which is unchanged. Use {new_entry.dataset_id} from now on."
            ),
            resources=views.resource_uris(new_entry.dataset_id),
        )