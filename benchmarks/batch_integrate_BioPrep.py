"""
Batch runner for orchestrator.py --task integrate across multiple folders.

Usage:
    python batch_integrate_BioPrep.py --folders 151507 151508 151509
    python batch_integrate_BioPrep.py --folders 151507 151508 151509 151510 151669 151670 151671 151672 151673 151674 151675 151676 --script orchestrator.py
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple


LOG_DIR = "/mnt/shared-storage-user/huyuling/DLPFC_integrated_data_origin_BioPrep"
SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "orchestrator.py")


def find_latest_log(folder: str, after_ts: float) -> Optional[str]:
    """Return the most recent run_log for `folder` created after `after_ts`."""
    pattern = os.path.join(LOG_DIR, f"run_log_{folder}_*.txt")
    candidates = [p for p in glob.glob(pattern) if os.path.getmtime(p) >= after_ts]
    return max(candidates, key=os.path.getmtime) if candidates else None


def parse_log(log_path: str) -> Tuple[bool, Dict[str, float]]:
    """
    Parse an orchestrator log file.

    Success requires BOTH:
      - '[Session Metrics]' block present
      - 'Succeeded: 1' line present

    Returns:
        (success, metrics_dict)
        metrics_dict: values from the [Session Metrics] block (empty on failure).
    """
    with open(log_path, encoding="utf-8", errors="replace") as f:
        content = f.read()

    has_session_metrics = "[Session Metrics]" in content
    has_succeeded = bool(re.search(r"Succeeded:\s*1", content))

    if not (has_session_metrics and has_succeeded):
        return False, {}

    metrics: Dict[str, float] = {}
    in_block = False
    for line in content.splitlines():
        if line.strip() == "[Session Metrics]":
            in_block = True
            continue
        if in_block:
            m = re.match(r"\s+(.+?)\s*:\s*([\d.]+)", line)
            if m:
                key = m.group(1).strip().lower().replace(" ", "_")
                val_str = re.sub(r"[^\d.]", "", m.group(2))
                try:
                    metrics[key] = float(val_str)
                except ValueError:
                    pass
            elif line.strip() == "":
                break  # blank line ends the block

    return True, metrics


def run_folder(folder: str, python: str, script: str) -> Tuple[bool, Dict[str, float], str]:
    """
    Run orchestrator.py for one folder.

    Returns:
        (success, metrics, log_path)
    """
    t_start = time.time()
    cmd = [python, script, "--task", "integrate", "--folder", folder]
    print(f"\n{'='*60}")
    print(f"[Batch] Running folder: {folder}")
    print(f"[Batch] Command: {' '.join(cmd)}")
    print(f"{'='*60}", flush=True)

    subprocess.run(cmd, capture_output=False)

    log_path = find_latest_log(folder, t_start)
    if log_path is None:
        print(f"[Batch] WARNING: No log file found for folder '{folder}'")
        return False, {}, ""

    success, metrics = parse_log(log_path)
    status = "SUCCESS" if success else "FAILURE"
    print(f"[Batch] {folder}: {status}  (log: {os.path.basename(log_path)})")
    if metrics:
        for k, v in metrics.items():
            print(f"  {k}: {v}")
    return success, metrics, log_path


def summarize(results: List[Dict]) -> None:
    """Print aggregate summary across all folders."""
    total = len(results)
    succeeded = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]

    print(f"\n{'='*60}")
    print("BATCH SUMMARY")
    print(f"{'='*60}")
    print(f"Total folders : {total}")
    print(f"Succeeded     : {len(succeeded)}  ({100 * len(succeeded) / total:.1f}%)")
    print(f"Failed        : {len(failed)}")

    if succeeded:
        all_keys: set = set()
        for r in succeeded:
            all_keys.update(r["metrics"].keys())

        print("\nAverage metrics (successful runs only):")
        for key in sorted(all_keys):
            vals = [r["metrics"][key] for r in succeeded if key in r["metrics"]]
            if not vals:
                continue
            avg = sum(vals) / len(vals)
            is_time = "time" in key or "elapsed" in key
            unit = "s" if is_time else ""
            print(f"  {key}: {avg:.2f}{unit}  (n={len(vals)})")

    print(f"\nSucceeded folders: {[r['folder'] for r in succeeded]}")
    print(f"Failed    folders: {[r['folder'] for r in failed]}")

    if failed:
        print("\nFailed folder details:")
        for r in failed:
            print(f"  {r['folder']}: log={r.get('log', 'N/A')}")


def main():
    parser = argparse.ArgumentParser(
        description="Batch integrate multiple folders via orchestrator.py"
    )
    parser.add_argument(
        "--folders", nargs="+", required=True,
        help="List of folder names, e.g. --folders 151507 151508 151509"
    )
    parser.add_argument(
        "--script", default=SCRIPT,
        help="Path to orchestrator.py (default: same directory as this script)"
    )
    parser.add_argument(
        "--python", default=sys.executable,
        help="Python interpreter to use (default: current interpreter)"
    )
    args = parser.parse_args()

    results: List[Dict] = []
    for folder in args.folders:
        success, metrics, log_path = run_folder(folder, args.python, args.script)
        results.append({
            "folder": folder,
            "success": success,
            "metrics": metrics,
            "log": log_path,
        })

    summarize(results)


if __name__ == "__main__":
    main()
