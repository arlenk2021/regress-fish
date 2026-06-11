"""make lint-leakage — static enforcement of ADR-0005.

Two checks against everything under model/:
  1. NO random/shuffled splits. Greps for forbidden symbols that imply a
     non-temporal split (the classic time-series leakage sin):
       - sklearn.model_selection.train_test_split
       - KFold / StratifiedKFold / ShuffleSplit / cross_val_*
       - .sample(  / np.random.shuffle / random_split
  2. Feature access ONLY via the as-of API. Any module under model/ that
     touches raw observation tables directly (ndbc_obs / tide_obs / flow_obs /
     lunar_obs) instead of going through ``features_asof`` is a leakage risk.

Exit non-zero on any violation. This runs on our OWN code and must pass.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO / "model"

# (regex, human reason)
FORBIDDEN_SPLITS = [
    (r"\btrain_test_split\b", "random train/test split forbidden (ADR-0005 §2)"),
    (r"\bStratifiedKFold\b", "StratifiedKFold is a random/shuffled split"),
    (r"\bShuffleSplit\b", "ShuffleSplit is a random split"),
    (r"\bcross_val_score\b", "cross_val_* uses random folds"),
    (r"\bcross_validate\b", "cross_val_* uses random folds"),
    (r"\bnp\.random\.shuffle\b", "shuffling rows breaks temporal order"),
    (r"\.sample\(\s*frac", "DataFrame.sample(frac=...) is a random split"),
    (r"\brandom_split\b", "random_split forbidden"),
]
# KFold but NOT TimeSeries... constructs; allow the word in comments naming the
# rule, so require it as a call/import token, not in a '# ...forbidden' note.
KFOLD = re.compile(r"\bKFold\b")

# Direct raw-table access (bypassing features_asof) outside the feature store.
RAW_TABLES = re.compile(r"\b(ndbc_obs|tide_obs|flow_obs|lunar_obs)\b")


def _strip_comments(line: str) -> str:
    # crude: drop everything after a # not inside a string. Good enough to avoid
    # flagging rule names written in comments/docstrings.
    in_s = None
    out = []
    for ch in line:
        if in_s:
            out.append(ch)
            if ch == in_s:
                in_s = None
        elif ch in "\"'":
            in_s = ch
            out.append(ch)
        elif ch == "#":
            break
        else:
            out.append(ch)
    return "".join(out)


def check_file(path: Path) -> list[str]:
    violations = []
    in_docstring = False
    quote = None
    for i, raw in enumerate(path.read_text().splitlines(), 1):
        # skip triple-quoted docstrings entirely (rules are explained there)
        stripped = raw.strip()
        if not in_docstring and (stripped.startswith('"""') or stripped.startswith("'''")):
            quote = stripped[:3]
            if stripped.count(quote) >= 2 and len(stripped) > 3:
                continue  # one-line docstring
            in_docstring = True
            continue
        if in_docstring:
            if quote in raw:
                in_docstring = False
            continue

        code = _strip_comments(raw)
        for pat, reason in FORBIDDEN_SPLITS:
            if re.search(pat, code):
                violations.append(f"{path.relative_to(REPO)}:{i}: {reason} -> {stripped}")
        if KFOLD.search(code) and "TimeSeries" not in code:
            violations.append(
                f"{path.relative_to(REPO)}:{i}: KFold is a random split -> {stripped}"
            )
        # raw-table access in model/: allowed ONLY for whitelisted comparison
        # that itself goes through features_asof. We forbid SQL/df references to
        # raw obs tables anywhere under model/.
        if RAW_TABLES.search(code):
            violations.append(
                f"{path.relative_to(REPO)}:{i}: direct raw-table access in model/; "
                f"use features_asof (ADR-0005 §1) -> {stripped}"
            )
    return violations


def main() -> int:
    files = sorted(MODEL_DIR.rglob("*.py"))
    all_violations = []
    for f in files:
        all_violations += check_file(f)

    if all_violations:
        print("[lint-leakage] FAIL — leakage risks found:")
        for v in all_violations:
            print("  " + v)
        return 1
    print(f"[lint-leakage] PASS — scanned {len(files)} files under model/; "
          f"no random splits, as-of API only.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
