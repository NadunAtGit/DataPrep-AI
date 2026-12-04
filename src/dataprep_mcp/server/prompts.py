"""MCP prompts: reusable workflows that users start from the client."""

from typing import Annotated
from urllib.parse import quote

from fastmcp import FastMCP
from pydantic import Field


def register_prompts(mcp: FastMCP) -> None:
    @mcp.prompt(
        name="analyze_new_dataset",
        description="Load a dataset, check its quality and summarise the findings",
    )
    def analyze_new_dataset(
        path: Annotated[str, Field(description="Absolute path to the dataset file")],
    ) -> str:
        return (
            f"Analyse the dataset at {path}.\n\n"
            "1. Call load_dataset with this path.\n"
            "2. Call get_overview with the returned dataset_id.\n"
            "3. Call assess_quality and report the issues grouped by severity, high first.\n"
            "4. For each issue, keep the measured facts separate from the suggestions.\n"
            "5. Do not change any data. Finish by asking me which column, if any, "
            "I want to predict."
        )

    @mcp.prompt(
        name="explain_quality_issues",
        description="Explain a dataset's quality report for a chosen audience",
    )
    def explain_quality_issues(
        dataset_id: Annotated[str, Field(description="ID returned by load_dataset")],
        audience: Annotated[str, Field(description="beginner or expert")] = "beginner",
    ) -> str:
        return (
            f"Read the resource dataset://{dataset_id}/quality "
            f"(or call assess_quality with dataset_id {dataset_id}).\n\n"
            f"Explain each issue for a {audience}: what it means, why it matters for "
            "analysis or machine learning, and the suggested fix. "
            "Use only the numbers in the report; do not invent values."
        )

    @mcp.prompt(
        name="investigate_column",
        description="Look closely at one column: profile, outliers and usefulness",
    )
    def investigate_column(
        dataset_id: Annotated[str, Field(description="ID returned by load_dataset")],
        column: Annotated[str, Field(description="Column name")],
    ) -> str:
        uri = f"dataset://{dataset_id}/columns/{quote(column, safe='')}"
        return (
            f"Investigate the column '{column}' in dataset {dataset_id}.\n\n"
            f"1. Read the resource {uri} for its profile.\n"
            f"2. If it is numeric, call detect_outliers with columns=['{column}'].\n"
            "3. Summarise its type, missing values, distribution and any issues.\n"
            "4. Say whether it looks useful as a model feature, and why."
        )

    @mcp.prompt(
        name="prepare_for_modeling",
        description="Choose a target, review preprocessing and apply approved cleaning",
    )
    def prepare_for_modeling(
        dataset_id: Annotated[str, Field(description="ID returned by load_dataset")],
        target: Annotated[str, Field(description="Column you want to predict")],
    ) -> str:
        return (
            f"Prepare dataset {dataset_id} for predicting '{target}'.\n\n"
            f"1. Call analyze_target for '{target}'. Show me the suggested task and any "
            "warnings, and ask me to confirm the target. Wait for my answer.\n"
            "2. After I confirm, call set_target.\n"
            "3. Call recommend_preprocessing. Explain the cleaning operations, and explain "
            "why the pipeline steps are applied later, at training time.\n"
            "4. Call apply_preprocessing. I will approve operations in the form it shows.\n"
            "5. Report the new dataset id and compare the before and after statistics."
        )

    @mcp.prompt(
        name="explain_ml_recommendation",
        description="Explain the ML recommendation for a dataset in plain language",
    )
    def explain_ml_recommendation(
        dataset_id: Annotated[str, Field(description="ID returned by load_dataset")],
        audience: Annotated[str, Field(description="beginner or expert")] = "beginner",
    ) -> str:
        return (
            f"Call recommend_ml_approach for dataset {dataset_id} and explain the result "
            f"to a {audience}.\n\n"
            "1. Start with any leakage_warnings: they can make a model look far better "
            "than it is.\n"
            "2. Say which task was chosen and why (task_reason), and ask me to confirm it "
            "matches what I want to predict.\n"
            "3. Explain the primary metric and why it suits this data.\n"
            "4. For each algorithm, give its role, its reasons and its limitations. "
            "Explain why the baseline matters.\n"
            "5. Explain the validation plan and the pipeline steps.\n"
            "Use only the facts and numbers in the result. Keep measured facts "
            "(dataset_facts) separate from suggestions, and do not invent scores."
        )