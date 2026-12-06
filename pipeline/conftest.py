"""Every test: the quota ledger in a temporary file, the local routing, and NO API key in the environment (a module
that loads .env at import cannot hand a real key to a test: no test can make a live call or use quota)."""
import pytest

KEY_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "Timeline_Key",
            "GEMINI_BRIEF_API_KEY", "GEMINI_ER_API_KEY", "GEMINI_TIMELINE_API_KEY", "GEMINI_ROLES_API_KEY",
            "GEMINI_VIDEO_API_KEY", "GROQ_TEXT_API_KEY", "GROQ_AUDIO_API_KEY", "GROQ_FIR_API_KEY", "GROQ_CRITIQUE_API_KEY",
            "GROQ_CRITIQUE_BACKUP_API_KEY")


@pytest.fixture(autouse=True)
def _isolated_llm_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_QUOTA_LEDGER", str(tmp_path / "ledger.json"))
    monkeypatch.setenv("LLM_ROUTING", "local")
    for name in ("LLM_LOCAL_ONLY", "LLM_ESCALATE", "LLM_KEY_PROJECTS", "LLM_CACHE", "LLM_SAFETY_MARGIN") + KEY_VARS:
        monkeypatch.delenv(name, raising=False)
