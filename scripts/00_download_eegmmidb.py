"""Download PhysioNet EEGMMIDB imagery runs (4, 6, 8, 10, 12, 14) for S001-S109 via MNE."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import mne

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bci_study.config import ALL_IMAGERY_RUNS, DATA_DIR, RESULTS_DIR


def download_one_subject(subject_id: int) -> dict:
    """Download the six motor-imagery runs for one subject via MNE."""
    try:
        paths = mne.datasets.eegbci.load_data(
            subjects=subject_id,
            runs=list(ALL_IMAGERY_RUNS),
            path=str(DATA_DIR),
            update_path=False,
            verbose="ERROR",
        )
        missing = [Path(p).resolve().relative_to(PROJECT_ROOT).as_posix() for p in paths if not Path(p).exists()]
        return {
            "subject_id": subject_id,
            "ok": len(missing) == 0,
            "files": [Path(p).resolve().relative_to(PROJECT_ROOT).as_posix() for p in paths],
            "missing": missing,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "subject_id": subject_id,
            "ok": False,
            "files": [],
            "missing": [],
            "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    base_dir = DATA_DIR / "MNE-eegbci-data" / "files" / "eegmmidb" / "1.0.0"
    base_dir.mkdir(parents=True, exist_ok=True)
    for sid in range(1, 110):
        (base_dir / f"S{sid:03d}").mkdir(parents=True, exist_ok=True)

    results = []
    # 4 concurrent downloads keeps PhysioNet load polite while finishing 109 subjects quickly
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(download_one_subject, sid): sid for sid in range(1, 110)}
        done_count = 0
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            done_count += 1
            if done_count % 15 == 0 or not res["ok"] or done_count == 109:
                print(
                    f"[{done_count}/109] S{res['subject_id']:03d} ok={res['ok']}",
                    flush=True,
                )

    results.sort(key=lambda r: r["subject_id"])
    failed = [r for r in results if not r["ok"]]
    out_path = RESULTS_DIR / "download_status.json"
    out_path.write_text(
        json.dumps(
            {
                "total_subjects_requested": 109,
                "runs_requested": list(ALL_IMAGERY_RUNS),
                "n_succeeded": len(results) - len(failed),
                "n_failed": len(failed),
                "failed_subjects": failed,
                "subjects": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved download status to {out_path}. Succeeded: {109 - len(failed)}/109.")
    if failed:
        print("ERROR: Some PhysioNet subjects failed to download:", failed, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
