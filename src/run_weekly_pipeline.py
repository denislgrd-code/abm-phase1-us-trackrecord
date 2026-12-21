"""
Orchestrateur de production gelé — Pod #1 US Liquid (abm_phase1)
Enchaîne : track_weekly.py -> health_check.py -> export_weekly_brief.py -> scellement SHA-256.
"""

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import subprocess
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
TRACK_DIR = ROOT / "data" / "tracking"
OUT_DIR = ROOT / "data" / "outputs"
SEAL_CSV = TRACK_DIR / "audit_seal.csv"
LOG_FILE = TRACK_DIR / "pipeline_run.log"


def sha256_file(path: Path) -> str:
    if not path.exists():
        return "MISSING"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_step(script_name: str, log_lines: list[str]) -> int:
    script = SRC / script_name
    cmd = [sys.executable, str(script)]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    log_lines.append(f"--- {script_name} (rc={proc.returncode}) ---")
    if proc.stdout.strip():
        log_lines.append(proc.stdout.strip())
    if proc.stderr.strip():
        log_lines.append("[STDERR] " + proc.stderr.strip())
    print(f"[STEP] {script_name:24s} -> rc={proc.returncode}")
    return proc.returncode


def main() -> int:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    log_lines = [f"\n================ RUN {now_utc} ================"]

    # 1. Mise a jour yfinance + scoring BLEND_50_50_V0.2_SPREAD + allocation
    rc1 = run_step("track_weekly.py", log_lines)
    if rc1 != 0:
        write_log(log_lines)
        return rc1

    # 2. Controle d'integrite strict (NaN, sauts > 25%, synchro dates)
    rc2 = run_step("health_check.py", log_lines)
    if rc2 != 0:
        log_lines.append("[ABORT] Health check en echec : export et scellement suspendus.")
        write_log(log_lines)
        return rc2

    # 3. Export du brief hebdomadaire 1 page + allocation UCITS
    rc3 = run_step("export_weekly_brief.py", log_lines)
    if rc3 != 0:
        write_log(log_lines)
        return rc3

    # 4. Scellement SHA-256 (preuve de non-retouche du code et des signaux)
    alloc_path = OUT_DIR / "target_allocation_ucits_latest.csv"
    hist_path = TRACK_DIR / "history_v02.csv"
    engine_path = SRC / "core" / "engine.py"

    alloc_df = pd.read_csv(alloc_path)
    sig_date = str(alloc_df["date"].dropna().iloc[0])[:10] if "date" in alloc_df.columns else now_utc[:10]
    brief_path = OUT_DIR / f"brief_{sig_date}.md"

    seal_row = pd.DataFrame([{
        "run_utc": now_utc,
        "signal_date": sig_date,
        "model_version": "BLEND_50_50_V0.2_SPREAD",
        "sha256_engine": sha256_file(engine_path),
        "sha256_history_v02": sha256_file(hist_path),
        "sha256_alloc_ucits": sha256_file(alloc_path),
        "sha256_brief": sha256_file(brief_path),
    }])

    TRACK_DIR.mkdir(parents=True, exist_ok=True)
    if SEAL_CSV.exists():
        old = pd.read_csv(SEAL_CSV)
        out = pd.concat([old, seal_row], ignore_index=True)
    else:
        out = seal_row
    out.to_csv(SEAL_CSV, index=False)

    log_lines.append(f"[SEAL] Date={sig_date} | brief_sha256={seal_row['sha256_brief'].iloc[0][:16]}...")
    write_log(log_lines)
    run_step("git_timestamp.py", log_lines)
    print(f"[OK] Pod US scelle au {sig_date} -> {SEAL_CSV}")
    return 0


def write_log(lines: list[str]) -> None:
    TRACK_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())

