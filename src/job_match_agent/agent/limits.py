"""The bounds of one run: model calls, the time budget and its report reserve."""

from typing import Self

from pydantic import Field, model_validator

from job_match_agent.agent.base import _Frozen


class AgentLimits(_Frozen):
    """Bounds of one run. The last model call is always the report call."""

    max_model_calls: int = Field(default=6, ge=2)
    time_budget_s: float = Field(default=600.0, gt=0)
    report_reserve_s: float = Field(default=120.0, ge=0)
    tool_reminder: bool = True

    @model_validator(mode="after")
    def _reserve_fits_budget(self) -> Self:
        if self.report_reserve_s >= self.time_budget_s:
            raise ValueError("report_reserve_s must be less than time_budget_s")
        return self


DEFAULT_LIMITS = AgentLimits()


def report_reserve_reached(limits: AgentLimits, elapsed_s: float) -> bool:
    """True once only the report reserve is left of the time budget."""
    return elapsed_s >= limits.time_budget_s - limits.report_reserve_s
