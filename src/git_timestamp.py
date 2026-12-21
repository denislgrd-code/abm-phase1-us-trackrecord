"""
Horodatage externe automatique (Git commit + push non-bloquant) pour Pod #1 US.
Ne commit que les fichiers de suivi, briefs et scellements SHA-256.
"""

from pathlib import Path
import subprocess
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEAL_CSV = ROOT / "data" / "tracking" / "audit_seal.csv"


def run_git(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True)


def main() -> int:
    if not (ROOT / ".git").exists():
        print("[GIT] Depot non initialise — horodatage ignore.")
        return 0

    sig_date = "unknown"
    if SEAL_CSV.exists():
        df = pd.read_csv(SEAL_CSV)
        if not df.empty and "signal_date" in df.columns:
            sig_date = str(df["signal_date"].iloc[-1])[:10]

    run_git([
        "add",
        "README_CIO.md",
        "data/tracking/history_v02.csv",
        "data/tracking/allocation_history.csv",
        "data/tracking/audit_seal.csv",
        "data/outputs/target_allocation_ucits_latest.csv",
    ])
    for brief in (ROOT / "data" / "outputs").glob("brief_*.md"):
        run_git(["add", str(brief.relative_to(ROOT))])

    diff = run_git(["diff", "--cached", "--quiet"])
    if diff.returncode == 0:
        print("[GIT] Aucun changement a horodater.")
        return 0

    c = run_git(["commit", "-m", f"seal: weekly track record {sig_date}"])
    if c.returncode != 0:
        print(f"[GIT][WARN] Commit ignore : {c.stderr.strip()}")
        return 0

    p = run_git(["push", "origin", "main"])
    if p.returncode != 0:
        print(f"[GIT][WARN] Push hors-ligne/echoue (commit conserve en local) : {p.stderr.strip()}")
        return 0

    print(f"[GIT][OK] Track record horodate sur origin/main ({sig_date}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
