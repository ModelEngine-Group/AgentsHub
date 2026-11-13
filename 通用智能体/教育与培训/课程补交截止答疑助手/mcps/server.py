"""Read-only MCP calendar tool for the course submission demo."""

from datetime import date, timedelta
import re

from fastmcp import FastMCP


mcp = FastMCP("course-submission-calendar")


def calculate_deadline(approved_date, business_days, cutoff_time, excluded_dates=()):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", approved_date):
        raise ValueError("approved_date must use YYYY-MM-DD")
    if not 1 <= business_days <= 30:
        raise ValueError("business_days must be between 1 and 30")
    if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", cutoff_time):
        raise ValueError("cutoff_time must use 24-hour HH:MM")
    if len(excluded_dates) > 60:
        raise ValueError("At most 60 excluded dates are supported")
    day = date.fromisoformat(approved_date)
    excluded = {date.fromisoformat(value) for value in excluded_dates}
    counted = []
    while len(counted) < business_days:
        day += timedelta(days=1)
        if day.weekday() < 5 and day not in excluded:
            counted.append(day.isoformat())
    return {
        "deadline": f"{day.isoformat()} {cutoff_time}",
        "timezone": "Asia/Shanghai",
        "counted_dates": counted,
    }


@mcp.tool
def course_business_deadline(
    approved_date: str,
    business_days: int,
    cutoff_time: str,
    excluded_dates: list[str] | None = None,
) -> dict:
    """Calculate a deadline after approval, skipping weekends and explicitly excluded dates.

    approved_date uses YYYY-MM-DD and cutoff_time uses 24-hour HH:MM.
    The approval day is excluded. Holidays are supplied explicitly in excluded_dates.
    """
    return calculate_deadline(approved_date, business_days, cutoff_time, excluded_dates or [])


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="0.0.0.0", port=8080)
