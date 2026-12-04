"""ForenSynth video modality agent: CCTV clip -> observation records."""
import sys
from pathlib import Path

# event_types, obs_format, evidence_manifest
_shared = str(Path(__file__).resolve().parents[2])
if _shared not in sys.path:
    sys.path.insert(0, _shared)
