#!/usr/bin/env python3
"""
Run pipeline/run_case.py with the network switched off: every outbound connection raises, and the API key
variables are blanked for this process only (.env is neither read nor changed by this wrapper). Used by the mocked
end-to-end test and for a dry run of a case:

    .venv/Scripts/python.exe pipeline/offline_run.py --case SCN_PARCEL --manifest scenarios/SCN_PARCEL/case_manifest.json \
        --no-llm --output <tmp> --db <tmp>/f.db --skip-report --skip-eval
"""
from __future__ import annotations

import os
import runpy
import socket
import sys
from pathlib import Path

KEY_VARS = ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
            "GEMINI_BRIEF_API_KEY", "GEMINI_ER_API_KEY", "GEMINI_TIMELINE_API_KEY", "GEMINI_ROLES_API_KEY",
            "GEMINI_VIDEO_API_KEY", "GROQ_FIR_API_KEY", "GROQ_TEXT_API_KEY", "GROQ_AUDIO_API_KEY", "GROQ_CRITIQUE_API_KEY",
            "GROQ_CRITIQUE_BACKUP_API_KEY")


class NetworkBlocked(OSError):
    pass


def _blocked(*_a, **_k):
    raise NetworkBlocked("offline run: network access is blocked")


def main() -> None:
    for k in KEY_VARS:
        os.environ[k] = ""             # set (empty) so a .env loader without override leaves them empty
    os.environ["LLM_ROUTING"] = "local"
    socket.socket.connect = _blocked
    socket.socket.connect_ex = _blocked
    socket.create_connection = _blocked
    script = Path(__file__).resolve().parent / "run_case.py"
    sys.argv = [str(script)] + sys.argv[1:]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
