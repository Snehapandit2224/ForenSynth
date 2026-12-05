"""Fill in sha256 for every file listed in a case_manifest.json, and report missing files.

  python finalize_manifest.py CASE_ATM_107/case_manifest.json

Run it after the video and audio files are in place. Then run the repo's checker:
  python agents/field_agents/evidence_manifest.py --check CASE_ATM_107/case_manifest.json
"""
import hashlib, json, sys
from pathlib import Path

def main(p):
    p = Path(p); m = json.loads(p.read_text(encoding="utf-8")); root = p.parent; missing = []
    for e in m["evidence"]:
        f = root / e["path"]
        if f.exists():
            e["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
        else:
            e["sha256"] = None; missing.append(e["path"])
    p.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"updated {p}: {len(m['evidence']) - len(missing)} fingerprints written")
    for x in missing: print("  MISSING:", x)
    sys.exit(1 if missing else 0)

if __name__ == "__main__":
    main(sys.argv[1])
