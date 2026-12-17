"""The texts of a match run: the system message with the profile, the tool
reminder, the report request, and the default request."""

import json
from collections.abc import Sequence

from job_match_agent.agent.limits import AgentLimits
from job_match_agent.agent.report import MAX_REASON_CHARS, MAX_SKILLS
from job_match_agent.llm.chat import JsonObject, Message, UserMessage
from job_match_agent.profile.model import Profile, Role

TOOL_REMINDER = "Call another tool, or reply without a tool call if you have enough."


def add_reminder(messages: list[Message], step: int, limits: AgentLimits) -> bool:
    """Append ``TOOL_REMINDER`` before every gathering call after the first,
    unless ``limits`` turn it off. Returns whether it was added."""
    reminded = step > 1 and limits.tool_reminder
    if reminded:
        # llama3.2 shows the tool list only inside the last user message.
        messages.append(UserMessage(content=TOOL_REMINDER))
    return reminded


def drop_reminder(messages: list[Message], reminded: bool) -> None:
    """Remove the reminder ``add_reminder`` added, after a cut-off reply."""
    # Drop the reminder too: the report call never follows one, as after
    # max_calls.
    if reminded:
        messages.pop()


def system_prompt(profile: Profile) -> str:
    """Instructions and the profile, never the CV. Identical in every call, so
    Ollama caches it."""
    place = (
        "- The profile names no city; search where the request says.\n"
        if profile.city is None
        else f"- Search in {profile.city} with radius_km {profile.radius_km}, "
        "unless the request names another place.\n"
    )
    return (
        "You help a job seeker find suitable jobs on the job board of the German "
        "Bundesagentur für Arbeit. You work in a loop: call search_jobs and "
        "get_job_details as often as useful, and every tool result comes back "
        "to you. The tools have limits per run and tell you when one is reached.\n"
        "- Search with these job titles, German first: "
        f"{', '.join(profile.search_terms)}. Use one title per search.\n"
        f"{place}"
        "- Read the details of the most promising jobs before you judge them.\n"
        "- When you have enough information, reply with one short sentence and "
        "no tool call.\n\n"
        "The job seeker's profile:\n"
        f"<profile>\n{profile_text(profile)}\n</profile>"
    )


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


def report_prompt(schema: JsonObject, jobs: Sequence[tuple[str, str]]) -> str:
    """The request for the report: the schema, and the jobs as (ref, title)."""
    schema_json = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    job_lines = "".join(f"\n  - {ref}: {title}" for ref, title in jobs)
    return (
        "Write the report now. Reply only with JSON that follows this schema:\n"
        f"{schema_json}\n"
        f"- One item for each of these jobs, identified by its ref:{job_lines}\n"
        "- fit: strong, partial or weak, judged against the profile. "
        "Best fit first.\n"
        f"- matched_skills and missing_skills: at most {MAX_SKILLS} short "
        "entries each.\n"
        f"- reason: one sentence, at most {MAX_REASON_CHARS} characters."
    )


# The profile in a match run


def profile_text(profile: Profile) -> str:
    """The profile's CV facts for the match prompt, one line per field;
    empty fields are left out. Search terms, city and radius are
    instructions, not facts, so ``system_prompt`` states them itself."""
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


def default_request(profile: Profile) -> str | None:
    """The request when none is given: the search terms in the city. None
    without a city: then the request must name the place."""
    if profile.city is None:
        return None
    *first, last = profile.search_terms
    titles = f"{', '.join(first)} or {last}" if first else last
    return f"Find jobs as {titles} in {profile.city}."
