"""The agent: request mode's searches (``gather``), and the old flow of
gathering jobs with tools and a report checked by code (``run_agent``)."""

from job_match_agent.agent.events import (
    AgentEvent,
    AgentResult,
    GatherEvent,
    ModelCallEvent,
    ReportEvent,
    ReportSkippedEvent,
    StopEvent,
    StopReason,
    ToolCallEvent,
)
from job_match_agent.agent.limits import (
    DEFAULT_LIMITS,
    AgentLimits,
    report_reserve_reached,
)
from job_match_agent.agent.loop import Tools, gather, run_agent
from job_match_agent.agent.prompts import (
    TOOL_REMINDER,
    add_reminder,
    default_request,
    drop_reminder,
    gather_system_prompt,
    profile_text,
    report_prompt,
    system_prompt,
)
from job_match_agent.agent.report import (
    MAX_REASON_CHARS,
    MAX_SKILL_CHARS,
    MAX_SKILLS,
    AgentError,
    DraftItem,
    Fit,
    ReportDraft,
    ReportItem,
    parse_report,
    report_schema,
)

__all__ = [
    "DEFAULT_LIMITS",
    "MAX_REASON_CHARS",
    "MAX_SKILLS",
    "MAX_SKILL_CHARS",
    "TOOL_REMINDER",
    "AgentError",
    "AgentEvent",
    "AgentLimits",
    "AgentResult",
    "DraftItem",
    "Fit",
    "GatherEvent",
    "ModelCallEvent",
    "ReportDraft",
    "ReportEvent",
    "ReportItem",
    "ReportSkippedEvent",
    "StopEvent",
    "StopReason",
    "ToolCallEvent",
    "Tools",
    "add_reminder",
    "default_request",
    "drop_reminder",
    "gather",
    "gather_system_prompt",
    "parse_report",
    "profile_text",
    "report_prompt",
    "report_reserve_reached",
    "report_schema",
    "run_agent",
    "system_prompt",
]
