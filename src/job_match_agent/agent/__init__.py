"""The agent: gather jobs with tools, then a report checked by code."""

from job_match_agent.agent.events import (
    AgentEvent,
    AgentResult,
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
from job_match_agent.agent.loop import run_agent
from job_match_agent.agent.prompts import (
    TOOL_REMINDER,
    add_reminder,
    default_request,
    drop_reminder,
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
    "ModelCallEvent",
    "ReportDraft",
    "ReportEvent",
    "ReportItem",
    "ReportSkippedEvent",
    "StopEvent",
    "StopReason",
    "ToolCallEvent",
    "add_reminder",
    "default_request",
    "drop_reminder",
    "parse_report",
    "profile_text",
    "report_prompt",
    "report_reserve_reached",
    "report_schema",
    "run_agent",
    "system_prompt",
]
