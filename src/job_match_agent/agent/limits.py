"""The bounds of ``gather``: model calls and the tool reminder. The time
budget is the run's (``Budget``)."""

from pydantic import Field

from job_match_agent.base import _Frozen


class AgentLimits(_Frozen):
    max_model_calls: int = Field(default=3, ge=1)
    tool_reminder: bool = True
