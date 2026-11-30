"""ForenSynth v2: multimodal evidence -> timeline, report, scene and decision trace.

Design: docs/FORENSYNTH_V2_PROPOSAL.md. The LLM proposes; deterministic checkers decide;
everything is logged. Input enters only through a case bundle's case.yaml (I15).
"""

__version__ = "2.0.0a1"
SCHEMA_VERSION = "2.3"  # 2.3: Card.mapped_roles; 2.2: participant part "bystander" renamed "present"; 2.1: Card.described_roles
