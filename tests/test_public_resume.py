import json
from pathlib import Path
from datetime import datetime, timezone


RESUME_PATH = Path(__file__).resolve().parents[1] / "api" / "public_resume.json"


def walk(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key.lower(), item
            yield from walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)


def test_public_resume_projection_has_current_portfolio_career_facts():
    resume = json.loads(RESUME_PATH.read_text(encoding="utf-8"))
    assert resume["careerStart"] == "2018-03"
    start_year, start_month = map(int, resume["careerStart"].split("-"))
    now = datetime.now(timezone.utc)
    years = max(0, ((now.year - start_year) * 12 + now.month - start_month) // 12)
    assert f"{years}+ years" in resume["personal"]["summary"]
    assert resume["experience"][0]["date"] == {"start": "2024-07", "present": True}
    assert resume["experience"][1]["date"] == {"start": "2021-07", "end": "2024-07"}
    assert resume["experience"][-1]["date"]["start"] == "2018-03"
    all_skills = {skill for group in resume["skills"] for skill in group["skills"]}
    assert {"Agentic AI", "LangGraph", "LangChain", "MCP"} <= all_skills


def test_public_resume_projection_uses_public_allowlist_only():
    resume = json.loads(RESUME_PATH.read_text(encoding="utf-8"))
    keys = {key for key, _ in walk(resume)}
    assert not keys.intersection({"contact", "email", "phone", "avatar", "socials", "password", "token", "secret"})
    serialized = json.dumps(resume, ensure_ascii=False).casefold()
    assert "have to come" not in serialized and "have-to-come" not in serialized and "havetocome" not in serialized
    assert "synthetic_private_sentinel" not in serialized
    assert "@" not in serialized
    assert "https://" not in serialized
    assert "your name" not in serialized and "example.com" not in serialized and "replace me" not in serialized
