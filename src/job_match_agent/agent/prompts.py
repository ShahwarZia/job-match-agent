"""The texts of request mode: the system message with the profile and the
tool reminder; and ``profile_text``, the profile in every model prompt of a
match run."""

from job_match_agent.agent.limits import AgentLimits
from job_match_agent.llm.chat import Message, UserMessage
from job_match_agent.profile.model import Profile, Role

TOOL_REMINDER = "Call another tool, or reply without a tool call if you have enough."


def add_reminder(messages: list[Message], step: int, limits: AgentLimits) -> None:
    """Append ``TOOL_REMINDER`` before every call after the first, unless
    ``limits`` turn it off."""
    if step > 1 and limits.tool_reminder:
        # llama3.2 shows the tool list only inside the last user message.
        messages.append(UserMessage(content=TOOL_REMINDER))


def gather_system_prompt(profile: Profile) -> str:
    """Request mode: instructions and the profile, never the CV. Identical in
    every call, so Ollama caches it."""
    place = (
        "- where: the place the request names; the profile names no city.\n"
        if profile.city is None
        else f"- where: {profile.city} with radius_km {profile.radius_km}, "
        "unless the request names another place.\n"
    )
    return (
        "You turn a job seeker's request into searches on the job board of the "
        "German Bundesagentur für Arbeit. Call search_jobs; every job found is "
        "read and rated after you finish, so you only choose the searches.\n"
        "- what: one job title or skill per search, never a place. German "
        f"first, for example: {', '.join(profile.search_terms)}.\n"
        f"{place}"
        "- When the searches cover the request, reply with one short sentence "
        "and no tool call.\n\n"
        "The job seeker's profile:\n"
        f"<profile>\n{profile_text(profile)}\n</profile>"
    )


# The profile in a match run


def profile_text(profile: Profile) -> str:
    """The profile's CV facts for the match prompts, one line per field;
    empty fields are left out. Search terms, city and radius are
    instructions, not facts, so ``gather_system_prompt`` states them itself."""
    languages = (
        entry.language if entry.level is None else f"{entry.language} ({entry.level})"
        for entry in profile.languages
    )
    fields = (
        ("Skills", ", ".join(profile.skills)),
        ("Roles", "; ".join(f"{r.title} ({_years(r)})" for r in profile.roles)),
        ("Education", "; ".join(profile.education)),
        ("Languages", "; ".join(languages)),
    )
    return "\n".join(f"{name}: {value}" for name, value in fields if value)


def _years(role: Role) -> str:
    if role.start_year is None:
        return "ongoing" if role.end_year is None else f"until {role.end_year}"
    end = "today" if role.end_year is None else str(role.end_year)
    return f"{role.start_year} to {end}"
