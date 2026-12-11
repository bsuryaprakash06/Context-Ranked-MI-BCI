"""PhysioNet EEGMMIDB dataset audit, exclusion checks, and deterministic subject splitting."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from bci_study.config import (
    ALL_IMAGERY_RUNS,
    CLASS_NAMES,
    DATA_DIR,
    DEV_FRACTION,
    EXPECTED_N_EEG_CHANNELS,
    EXPECTED_SFREQ,
    IMAGERY_RUNS_FF,
    IMAGERY_RUNS_LR,
    MASTER_SEED,
    MIN_CUE_DURATION_SEC,
    MIN_TRIALS_PER_CLASS,
)


def get_eegbci_base_dir(data_dir: Path = DATA_DIR) -> Path:
    """Return the root directory where MNE stores EEGMMIDB EDF files."""
    return data_dir / "MNE-eegbci-data" / "files" / "eegmmidb" / "1.0.0"


def get_run_path(subject_id: int, run: int, data_dir: Path = DATA_DIR) -> Path:
    """Return expected local EDF path for a subject and run."""
    return get_eegbci_base_dir(data_dir) / f"S{subject_id:03d}" / f"S{subject_id:03d}R{run:02d}.edf"


@dataclass
class RunAudit:
    subject_id: int
    run: int
    block: str
    exists: bool
    readable: bool
    read_error: str | None
    sfreq: float | None
    n_channels: int | None
    n_samples: int | None
    duration_sec: float | None
    has_nan_or_inf: bool
    n_flat_channels: int
    flat_channels: list[str]
    std_ch_names: list[str]
    n_t0: int
    n_t1: int
    n_t2: int
    other_annotations: list[str]
    cue_dur_min: float | None
    cue_dur_median: float | None
    cue_dur_max: float | None
    usable_t1_4s_open: int
    usable_t2_4s_open: int
    usable_t1_4s_closed: int
    usable_t2_4s_closed: int


def audit_single_run(subject_id: int, run: int, data_dir: Path = DATA_DIR) -> RunAudit:
    """Inspect a single EDF run file without modifying data."""
    block = "LR_fist" if run in IMAGERY_RUNS_LR else "FF_fists_feet"
    edf_path = get_run_path(subject_id, run, data_dir)
    if not edf_path.exists():
        return RunAudit(
            subject_id=subject_id,
            run=run,
            block=block,
            exists=False,
            readable=False,
            read_error="Missing EDF file",
            sfreq=None,
            n_channels=None,
            n_samples=None,
            duration_sec=None,
            has_nan_or_inf=False,
            n_flat_channels=0,
            flat_channels=[],
            std_ch_names=[],
            n_t0=0,
            n_t1=0,
            n_t2=0,
            other_annotations=[],
            cue_dur_min=None,
            cue_dur_median=None,
            cue_dur_max=None,
            usable_t1_4s_open=0,
            usable_t2_4s_open=0,
            usable_t1_4s_closed=0,
            usable_t2_4s_closed=0,
        )

    try:
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")
        mne.datasets.eegbci.standardize(raw)
    except Exception as exc:  # noqa: BLE001
        return RunAudit(
            subject_id=subject_id,
            run=run,
            block=block,
            exists=True,
            readable=False,
            read_error=f"{type(exc).__name__}: {exc}",
            sfreq=None,
            n_channels=None,
            n_samples=None,
            duration_sec=None,
            has_nan_or_inf=False,
            n_flat_channels=0,
            flat_channels=[],
            std_ch_names=[],
            n_t0=0,
            n_t1=0,
            n_t2=0,
            other_annotations=[],
            cue_dur_min=None,
            cue_dur_median=None,
            cue_dur_max=None,
            usable_t1_4s_open=0,
            usable_t2_4s_open=0,
            usable_t1_4s_closed=0,
            usable_t2_4s_closed=0,
        )

    sfreq = float(raw.info["sfreq"])
    n_channels = len(raw.ch_names)
    n_samples = int(raw.n_times)
    duration_sec = float(n_samples / sfreq)
    times_end = float(raw.times[-1])

    data = raw.get_data()
    has_nan_or_inf = not bool(np.isfinite(data).all())
    ch_stds = np.std(data, axis=1)
    flat_channels = [ch for ch, sd in zip(raw.ch_names, ch_stds) if not np.isfinite(sd) or sd < 1e-12]

    t0_count = 0
    t1_onsets: list[float] = []
    t2_onsets: list[float] = []
    cue_durs: list[float] = []
    other_anns: set[str] = set()

    for onset, dur, desc in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description):
        d_str = str(desc).strip()
        if d_str == "T0":
            t0_count += 1
        elif d_str == "T1":
            t1_onsets.append(float(onset))
            cue_durs.append(float(dur))
        elif d_str == "T2":
            t2_onsets.append(float(onset))
            cue_durs.append(float(dur))
        else:
            other_anns.add(d_str)

    tmax_open = 4.0 - (1.0 / sfreq)
    tmax_closed = 4.0
    usable_t1_open = sum(1 for on in t1_onsets if on >= 0.0 and (on + tmax_open) <= times_end + 1e-9)
    usable_t2_open = sum(1 for on in t2_onsets if on >= 0.0 and (on + tmax_open) <= times_end + 1e-9)
    usable_t1_closed = sum(1 for on in t1_onsets if on >= 0.0 and (on + tmax_closed) <= times_end + 1e-9)
    usable_t2_closed = sum(1 for on in t2_onsets if on >= 0.0 and (on + tmax_closed) <= times_end + 1e-9)

    return RunAudit(
        subject_id=subject_id,
        run=run,
        block=block,
        exists=True,
        readable=True,
        read_error=None,
        sfreq=sfreq,
        n_channels=n_channels,
        n_samples=n_samples,
        duration_sec=duration_sec,
        has_nan_or_inf=has_nan_or_inf,
        n_flat_channels=len(flat_channels),
        flat_channels=flat_channels,
        std_ch_names=list(raw.ch_names),
        n_t0=t0_count,
        n_t1=len(t1_onsets),
        n_t2=len(t2_onsets),
        other_annotations=sorted(other_anns),
        cue_dur_min=float(min(cue_durs)) if cue_durs else None,
        cue_dur_median=float(np.median(cue_durs)) if cue_durs else None,
        cue_dur_max=float(max(cue_durs)) if cue_durs else None,
        usable_t1_4s_open=usable_t1_open,
        usable_t2_4s_open=usable_t2_open,
        usable_t1_4s_closed=usable_t1_closed,
        usable_t2_4s_closed=usable_t2_closed,
    )


def audit_all_subjects(
    data_dir: Path = DATA_DIR,
    subject_ids: range | list[int] = range(1, 110),
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Audit all subjects across the 6 imagery runs and determine exclusions."""
    run_records: list[RunAudit] = []
    for sid in subject_ids:
        for run in ALL_IMAGERY_RUNS:
            run_records.append(audit_single_run(sid, run, data_dir=data_dir))

    # Establish canonical 64-channel montage from S001R04 (or first valid 64-ch run)
    ref_channels: list[str] | None = None
    for rec in run_records:
        if rec.readable and rec.n_channels == EXPECTED_N_EEG_CHANNELS and abs((rec.sfreq or 0.0) - EXPECTED_SFREQ) < 1e-6:
            ref_channels = rec.std_ch_names
            break
    if ref_channels is None:
        raise RuntimeError("No valid 64-channel 160 Hz reference run found in dataset.")

    run_rows = []
    for rec in run_records:
        row = asdict(rec)
        row["ch_matches_ref_exact"] = (rec.std_ch_names == ref_channels) if rec.readable else False
        row["ch_matches_ref_set"] = (set(rec.std_ch_names) == set(ref_channels)) if rec.readable else False
        row["flat_channels"] = ";".join(rec.flat_channels)
        row["other_annotations"] = ";".join(rec.other_annotations)
        row.pop("std_ch_names")
        run_rows.append(row)
    run_df = pd.DataFrame(run_rows)

    subject_rows = []
    exclusions = []
    included_subjects = []

    by_subj: dict[int, list[RunAudit]] = {}
    for rec in run_records:
        by_subj.setdefault(rec.subject_id, []).append(rec)

    for sid in sorted(by_subj.keys()):
        recs = sorted(by_subj[sid], key=lambda r: r.run)
        reasons: list[str] = []

        missing_runs = [r.run for r in recs if not r.exists]
        if missing_runs:
            reasons.append(f"missing_runs={missing_runs}")

        unreadable_runs = [r.run for r in recs if r.exists and not r.readable]
        if unreadable_runs:
            reasons.append(f"unreadable_runs={unreadable_runs}")

        readable_recs = [r for r in recs if r.readable]
        sfreqs = sorted({r.sfreq for r in readable_recs if r.sfreq is not None})
        if any(r.sfreq is None or abs(r.sfreq - EXPECTED_SFREQ) > 1e-6 for r in readable_recs):
            reasons.append(f"unexpected_sfreq={sfreqs}")

        n_chs = sorted({r.n_channels for r in readable_recs if r.n_channels is not None})
        if any(r.n_channels != EXPECTED_N_EEG_CHANNELS for r in readable_recs):
            reasons.append(f"unexpected_n_channels={n_chs}")

        ch_mismatch_runs = [r.run for r in readable_recs if set(r.std_ch_names) != set(ref_channels)]
        if ch_mismatch_runs:
            reasons.append(f"channel_set_mismatch_runs={ch_mismatch_runs}")

        nan_runs = [r.run for r in readable_recs if r.has_nan_or_inf]
        if nan_runs:
            reasons.append(f"nan_or_inf_runs={nan_runs}")

        flat_runs = [f"R{r.run:02d}({','.join(r.flat_channels)})" for r in readable_recs if r.n_flat_channels > 0]
        if flat_runs:
            reasons.append(f"flat_channels={flat_runs}")

        cue_mins = [r.cue_dur_min for r in readable_recs if r.cue_dur_min is not None]
        cue_maxs = [r.cue_dur_max for r in readable_recs if r.cue_dur_max is not None]
        cue_meds = [r.cue_dur_median for r in readable_recs if r.cue_dur_median is not None]
        cue_min = float(min(cue_mins)) if cue_mins else None
        cue_max = float(max(cue_maxs)) if cue_maxs else None
        cue_med = float(np.median(cue_meds)) if cue_meds else None

        short_cue_runs = [
            f"R{r.run:02d}(min={r.cue_dur_min:.3f}s)"
            for r in readable_recs
            if r.cue_dur_min is not None and r.cue_dur_min < MIN_CUE_DURATION_SEC
        ]
        if short_cue_runs:
            reasons.append(f"short_cue_duration={short_cue_runs}")

        # Check cue timing spread: large cue duration deviations (> 5.5s) indicate altered timing protocol
        long_cue_runs = [
            f"R{r.run:02d}(max={r.cue_dur_max:.3f}s)"
            for r in readable_recs
            if r.cue_dur_max is not None and r.cue_dur_max > 5.5
        ]
        if long_cue_runs:
            reasons.append(f"anomalous_long_cue_duration={long_cue_runs}")

        lr_recs = [r for r in readable_recs if r.run in IMAGERY_RUNS_LR]
        ff_recs = [r for r in readable_recs if r.run in IMAGERY_RUNS_FF]

        n_left_raw = sum(r.n_t1 for r in lr_recs)
        n_right_raw = sum(r.n_t2 for r in lr_recs)
        n_fists_raw = sum(r.n_t1 for r in ff_recs)
        n_feet_raw = sum(r.n_t2 for r in ff_recs)

        n_left_4s = sum(r.usable_t1_4s_open for r in lr_recs)
        n_right_4s = sum(r.usable_t2_4s_open for r in lr_recs)
        n_fists_4s = sum(r.usable_t1_4s_open for r in ff_recs)
        n_feet_4s = sum(r.usable_t2_4s_open for r in ff_recs)

        n_left_4s_closed = sum(r.usable_t1_4s_closed for r in lr_recs)
        n_right_4s_closed = sum(r.usable_t2_4s_closed for r in lr_recs)
        n_fists_4s_closed = sum(r.usable_t1_4s_closed for r in ff_recs)
        n_feet_4s_closed = sum(r.usable_t2_4s_closed for r in ff_recs)

        min_class_trials = min(n_left_4s, n_right_4s, n_fists_4s, n_feet_4s)
        if min_class_trials < MIN_TRIALS_PER_CLASS:
            reasons.append(
                f"insufficient_trials(L={n_left_4s},R={n_right_4s},BF={n_fists_4s},FT={n_feet_4s})"
            )

        durations = [r.duration_sec for r in readable_recs if r.duration_sec is not None]
        dur_min = float(min(durations)) if durations else None
        dur_max = float(max(durations)) if durations else None

        excluded = len(reasons) > 0
        if excluded:
            exclusions.append(
                {
                    "subject_id": sid,
                    "subject_code": f"S{sid:03d}",
                    "reasons": "; ".join(reasons),
                    "sfreqs": ";".join(str(x) for x in sfreqs),
                    "dur_min_sec": dur_min,
                    "dur_max_sec": dur_max,
                    "cue_min_sec": cue_min,
                    "cue_max_sec": cue_max,
                    "n_left_4s": n_left_4s,
                    "n_right_4s": n_right_4s,
                    "n_fists_4s": n_fists_4s,
                    "n_feet_4s": n_feet_4s,
                }
            )
        else:
            included_subjects.append(sid)

        subject_rows.append(
            {
                "subject_id": sid,
                "subject_code": f"S{sid:03d}",
                "included": not excluded,
                "exclusion_reasons": "; ".join(reasons),
                "sfreqs": ";".join(str(x) for x in sfreqs),
                "n_channels_set": ";".join(str(x) for x in n_chs),
                "dur_min_sec": dur_min,
                "dur_max_sec": dur_max,
                "cue_dur_min_sec": cue_min,
                "cue_dur_median_sec": cue_med,
                "cue_dur_max_sec": cue_max,
                "n_left_raw": n_left_raw,
                "n_right_raw": n_right_raw,
                "n_fists_raw": n_fists_raw,
                "n_feet_raw": n_feet_raw,
                "n_left_4s_open": n_left_4s,
                "n_right_4s_open": n_right_4s,
                "n_fists_4s_open": n_fists_4s,
                "n_feet_4s_open": n_feet_4s,
                "n_left_4s_closed": n_left_4s_closed,
                "n_right_4s_closed": n_right_4s_closed,
                "n_fists_4s_closed": n_fists_4s_closed,
                "n_feet_4s_closed": n_feet_4s_closed,
                "total_trials_4s_open": n_left_4s + n_right_4s + n_fists_4s + n_feet_4s,
                "total_trials_4s_closed": n_left_4s_closed + n_right_4s_closed + n_fists_4s_closed + n_feet_4s_closed,
            }
        )

    subject_df = pd.DataFrame(subject_rows)

    # Deterministic Dev / Held-out Test split on included subjects
    rng = np.random.default_rng(MASTER_SEED)
    shuffled = list(included_subjects)
    rng.shuffle(shuffled)
    n_dev = int(round(len(shuffled) * DEV_FRACTION))
    dev_subjects = sorted(shuffled[:n_dev])
    test_subjects = sorted(shuffled[n_dev:])

    summary = {
        "n_total_subjects": len(subject_rows),
        "n_included": len(included_subjects),
        "n_excluded": len(exclusions),
        "n_dev": len(dev_subjects),
        "n_test": len(test_subjects),
        "master_seed": MASTER_SEED,
        "dev_fraction": DEV_FRACTION,
        "expected_sfreq": EXPECTED_SFREQ,
        "expected_n_channels": EXPECTED_N_EEG_CHANNELS,
        "canonical_channels": ref_channels,
        "class_names": list(CLASS_NAMES),
        "included_subjects": included_subjects,
        "dev_subjects": dev_subjects,
        "test_subjects": test_subjects,
        "exclusions": exclusions,
    }
    return subject_df, run_df, summary
