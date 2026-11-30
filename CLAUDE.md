# ForenSynth v2 (branch v2-design)

The design, the plan and the latest handoffs, loaded every session:

@docs/FORENSYNTH_V2_PROPOSAL.md
@docs/V2_WORK_PLAN.md
@docs/HANDOFF.md

## Rules for this branch

- The proposal is the source of truth. Anything not written there is not decided; suggest a
  change instead of improvising.
- Input enters only through a case bundle's `case.yaml` (proposal §4.0, I15). Never write file
  names, case ids, camera labels, device ids, phone numbers, emails or person names into code.
- Domain knowledge goes in `schemas/`, never in code. Don't add `FIX:` comments; a fix comes with
  a test that names no case.
- Don't copy v1 code without checking `docs/V2_AUDIT.md`. Case-specific patches are not carried
  over.
- Develop against the fixture bundles. Never tune thresholds on fixtures or on the locked test
  split.
- `forensynth/models/` is the shared contract: changes need both developers' approval and a
  `schema_version` bump.
- Every pull request adds an entry at the top of `docs/HANDOFF.md`.
- Don't commit or push unless asked. Keep secrets (`.env`, API keys) out of commits.
