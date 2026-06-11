"""make readme-scorecard — regenerate the README scorecard table from the
latest calibration numbers (data/artifacts/scorecard.json).

The table lives between the markers:
  <!-- SCORECARD:START --> ... <!-- SCORECARD:END -->
"""
from __future__ import annotations

import json
import sys

from pipeline.config import ARTIFACTS_DIR, REPO_ROOT

README = REPO_ROOT / "README.md"
START = "<!-- SCORECARD:START -->"
END = "<!-- SCORECARD:END -->"
SCORECARD = ARTIFACTS_DIR / "scorecard.json"


def build_table(sc: dict) -> str:
    skill = sc["skill_vs_climatology"]
    brier = sc["brier_model"]
    return (
        f"{START}\n"
        f"| Window | Brier ↓ | Skill vs. climatology | Reliability |\n"
        f"|--------|---------|----------------------|-------------|\n"
        f"| {sc['window']} | {brier:.4f} | {skill:+.4f} | "
        f"[curves](docs/methodology/calibration-report.md) |\n"
        f"\n"
        f"_**Simulated labels** — not real-world validated. "
        f"Generated {sc['generated_at_utc'][:19]}Z. See the "
        f"[calibration report](docs/methodology/calibration-report.md)._\n"
        f"{END}"
    )


def main() -> int:
    if not SCORECARD.exists():
        print("[readme-scorecard] no scorecard.json; run `make calibration-report` first")
        return 1
    sc = json.loads(SCORECARD.read_text())
    table = build_table(sc)

    text = README.read_text()
    if START in text and END in text:
        pre = text.split(START)[0]
        post = text.split(END)[1]
        new = pre + table + post
    else:
        # insert under the "Current scorecard" heading, replacing the stub table
        marker = "## Current scorecard (auto-updated weekly)\n"
        idx = text.index(marker) + len(marker)
        # drop the existing stub table (up to the next blank line after it)
        rest = text[idx:]
        # find end of stub: first occurrence of "\n## " (next section)
        nxt = rest.index("\n## ")
        new = text[:idx] + "\n" + table + "\n" + rest[nxt:]
    README.write_text(new)
    print(f"[readme-scorecard] updated {README} (Brier={sc['brier_model']:.4f}, "
          f"skill={sc['skill_vs_climatology']:+.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
