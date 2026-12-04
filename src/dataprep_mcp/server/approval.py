"""Ask the user to approve operations, using whatever the client supports.

Three paths, chosen from the capabilities the client declared:

1. MCP 2026-07-28 (multi-round-trip): the tool *returns* an InputRequiredResult
   holding a form. The client shows the form to the user, then calls the same
   tool again with the answer attached. The server keeps nothing in memory
   between the two calls: `request_state` carries what we need, sealed by
   FastMCP so the client cannot tamper with it.
2. Older protocol: the tool pushes an elicitation request with ctx.elicit()
   and waits for the answer.
3. No form support: the tool refuses and asks the model to get the user's
   answer in the conversation (see apply_preprocessing).
"""

from dataclasses import dataclass, field
from typing import Literal

import mcp_types
from fastmcp import Context
from fastmcp.server.elicitation import (
    AcceptedElicitation,
    DeclinedElicitation,
    ElicitConfig,
    handle_elicit_accept,
    parse_elicit_response_type,
)
from mcp_types.version import MODERN_PROTOCOL_VERSIONS

APPROVAL_KEY = "approval"
FORM_TITLE = "Operations to apply"


@dataclass
class Decision:
    status: Literal["approved", "declined", "cancelled"]
    method: Literal["form", "confirmed_in_conversation"]
    approved: list[str] = field(default_factory=list)


def client_supports_forms(ctx: Context) -> bool:
    """True when the client declared the elicitation capability."""
    try:
        wanted = mcp_types.ClientCapabilities(elicitation=mcp_types.ElicitationCapability())
        return bool(ctx.session.check_client_capability(wanted))
    except (AttributeError, RuntimeError, ValueError):  # no active session
        return False


def _is_modern(ctx: Context) -> bool:
    request = ctx.request_context
    return request is not None and request.protocol_version in MODERN_PROTOCOL_VERSIONS


def _choices(options: dict[str, str]) -> list[dict[str, dict[str, str]]]:
    # Multi-select with a readable title per option: [{id: {"title": ...}}]
    return [{option_id: {"title": title} for option_id, title in options.items()}]


def _approved(options: dict[str, str], chosen: list[str] | None) -> list[str]:
    chosen = chosen or []
    return [option_id for option_id in options if option_id in chosen]


def _from_form(
    answer: mcp_types.ElicitResult, config: ElicitConfig, options: dict[str, str]
) -> Decision:
    if answer.action == "accept":
        chosen = handle_elicit_accept(config, answer.content).data
        return Decision("approved", "form", _approved(options, chosen))
    return Decision("declined" if answer.action == "decline" else "cancelled", "form")


async def request_approval(
    ctx: Context, message: str, options: dict[str, str], state: str
) -> Decision | mcp_types.InputRequiredResult:
    """Ask the user to pick which options to approve.

    Returns a Decision, or (on 2026-07-28 connections) an InputRequiredResult
    that the tool must return as-is so the client can show the form.
    """
    if _is_modern(ctx):
        config = parse_elicit_response_type(_choices(options), response_title=FORM_TITLE)
        answer = (ctx.input_responses or {}).get(APPROVAL_KEY)
        # First call, or an answer that belongs to a different request: ask (again).
        if answer is None or ctx.request_state != state:
            form = mcp_types.ElicitRequestFormParams(
                message=message, requested_schema=config.schema
            )
            return mcp_types.InputRequiredResult(
                input_requests={APPROVAL_KEY: mcp_types.ElicitRequest(params=form)},
                request_state=state,
            )
        if not isinstance(answer, mcp_types.ElicitResult):
            raise ValueError("Unexpected response to the approval form.")
        return _from_form(answer, config, options)

    result = await ctx.elicit(message, _choices(options), response_title=FORM_TITLE)
    if isinstance(result, AcceptedElicitation):
        return Decision("approved", "form", _approved(options, result.data))
    if isinstance(result, DeclinedElicitation):
        return Decision("declined", "form")
    return Decision("cancelled", "form")