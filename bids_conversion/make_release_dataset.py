"""Build the shareable BIDS dataset (the OpenNeuro upload) from the lab's working BIDS folder.

The working folder is read only; everything is written to a new output folder.

    python bids_conversion/make_release_dataset.py --src ../bids --survey ../effort-survey \
        --out ../bids-release                     # everything
    python ... --steps toplevel survey            # only some steps
    python ... --steps eyetrack --subjects 01 02  # only some subjects

Steps (each one is idempotent and skips finished outputs unless --force):

  toplevel     dataset_description, README, CHANGES, participants, task events sidecar, stimuli/
  survey       sourcedata/effort-survey (participant-pool IDs removed) + phenotype/effort_survey
  eeg          sub-XX/eeg: BrainVision files, channels, electrodes, events
  beh          sub-XX/beh: trial table without dates, timestamps, or duplicate columns + sidecar
  eyetrack     sub-XX/eeg: EyeLink .asc -> BIDS eye-tracking physio (one file per eye) + physioevents
  derivatives  derivatives/sub-XX/eeg: preprocessed epochs (.fif, double precision) + flags

What is removed on the way out (de-identification):
  * participant-pool IDs (survey response Q1; `uniq_id` in the demographics table)
  * session dates and clock times (beh `date`/`timestamp`, scans.tsv `acq_time`, EyeLink header)
  * local file paths (EyeLink header)
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import config  # noqa: E402

TASK = "bodhi"
ALL_SUBS = [f"{i:02d}" for i in range(1, 23)]
EXCLUDED = {"16": "Session ended early due to excessive eye movements"}

AUTHORS = ["Brecken Marome", "Henry M. Jones", "Darius Suplica", "Edward Awh"]
PAPER = ("Marome, B., Jones, H. M., Suplica, D., & Awh, E. (in prep). Giving up on effort as an "
         "explanation of EEG-based signatures of working memory load.")
CODE_URL = "https://github.com/btmarome/bodhi"

STIM_PRESENTATION = {
    "OperatingSystem": "n/a",
    "SoftwareName": "PsychoPy",
    "SoftwareRRID": "RRID:SCR_006571",
    "ScreenDistance": 0.80,
    "ScreenOrigin": ["top", "left"],
    "ScreenRefreshRate": 120,
    "ScreenResolution": [1920, 1080],
    "ScreenSize": [0.532, 0.300],
}


def gz_text(path: Path):
    """Text-mode gzip with no filename or timestamp in the header (reproducible files)."""
    import io
    raw = open(path, "wb")
    gz = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6)
    return io.TextIOWrapper(gz, encoding="utf-8", newline="\n")


def copy_if_needed(src: Path, dst: Path, force: bool) -> None:
    """Copy unless dst already exists with the same size (so interrupted copies are redone)."""
    if force or not dst.exists() or dst.stat().st_size != src.stat().st_size:
        shutil.copy2(src, dst)


def wjson(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=4, ensure_ascii=False) + "\n")


def event_codes() -> dict:
    spec = importlib.util.spec_from_file_location("eeg_dict", REPO / "experiment/task/eeg_dict.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.EVENT_CODES


# ── toplevel ────────────────────────────────────────────────────────────────
def step_toplevel(a):
    out = a.out
    wjson(out / "dataset_description.json", {
        "Name": "BODHI: working memory load and cognitive effort (EEG + eye tracking)",
        "BIDSVersion": "1.10.0",
        "DatasetType": "raw",
        "License": "CC0",
        "Authors": AUTHORS,
        "HowToAcknowledge": f"Please cite: {PAPER}",
        "EthicsApprovals": ["The University of Chicago Institutional Review Board"],
        "ReferencesAndLinks": [CODE_URL],
        "GeneratedBy": [{"Name": "make_release_dataset.py", "CodeURL": CODE_URL}],
    })
    shutil.copy2(Path(__file__).with_name("README_dataset.md"), out / "README.md")
    (out / "CHANGES").write_text("1.0.0 2026-12-04\n  - Initial release.\n")

    # participants
    demo = pd.read_csv(a.survey / "demographics_per_subject.tsv", sep="\t", dtype=str)
    demo = demo.drop(columns=["uniq_id"]).rename(columns={"sub": "participant_id",
                                                          "hispanic_latino": "hispanic_latino"})
    demo = demo.set_index("participant_id").reindex([f"sub-{s}" for s in ALL_SUBS]).reset_index()
    demo["included"] = ["n" if p[4:] in EXCLUDED else "y" for p in demo["participant_id"]]
    demo["exclusion_reason"] = [EXCLUDED.get(p[4:], "n/a") for p in demo["participant_id"]]
    demo = demo.fillna("n/a").replace("", "n/a")
    demo.to_csv(out / "participants.tsv", sep="\t", index=False)
    wjson(out / "participants.json", {
        "participant_id": {"Description": "Participant identifier"},
        "age": {"Description": "Self-reported age at time of testing", "Units": "year"},
        "sex": {"Description": "Self-reported gender", "Levels": {"Female": "female", "Male": "male"}},
        "hispanic_latino": {"Description": "Self-reported Hispanic or Latino ethnicity"},
        "race": {"Description": "Self-reported race"},
        "included": {"Description": "Included in the analyzed sample",
                     "Levels": {"y": "included", "n": "excluded"}},
        "exclusion_reason": {"Description": "Reason for exclusion from the analyzed sample"},
    })

    # task-level events sidecar (inherited by every subject's events.tsv)
    codes = event_codes()
    wjson(out / f"task-{TASK}_events.json", {
        "onset": {"Description": "Event onset relative to the first sample of the recording", "Units": "s"},
        "duration": {"Description": "Event duration (0 = impulse)", "Units": "s"},
        "trial_type": {
            "Description": "Event name. Sample-array onsets are named by condition (see value). "
                           "Dot cloud set size 1: ss1_<extent>_<large|small>Chg; dot cloud set size 2: "
                           "ss2_<summed extent>_<adjacent|near|far>_<large|small>Chg; split disc "
                           "(conjunction): <feature>_ss<1|2> for single-feature blocks and "
                           "any_<feature>_ss<1|2> for multi-feature blocks, where <feature> is the "
                           "feature that changed. 'New Segment/' marks the start of the recording.",
            "Levels": {"New Segment/": "start of the EEG recording (code 99999)",
                       **{k: f"event code {v}" for k, v in codes.items()}},
        },
        "value": {"Description": "Parallel-port trigger code (also sent as EyeLink SYNC messages). "
                                 "1-4 fixation/delay/test onset/response; 11-26 dot cloud set size 1; "
                                 "31-72 dot cloud set size 2; 101-112 split disc; 201-211 block and "
                                 "phase starts; 220-222 correct/incorrect/rejected; 255 end; "
                                 "99999 recording start."},
        "sample": {"Description": "Event onset in samples from the first sample (0-indexed)"},
        "StimulusPresentation": STIM_PRESENTATION,
    })

    # stimuli
    st = out / "stimuli"
    if st.exists() and a.force:
        shutil.rmtree(st)
    if not st.exists():
        shutil.copytree(REPO / "experiment/task/images", st / "task")
        shutil.copytree(REPO / "experiment/survey/images", st / "survey")
    print("toplevel done")


# ── survey ──────────────────────────────────────────────────────────────────
def step_survey(a):
    src = a.survey / "data"
    dst = a.out / "sourcedata" / "effort-survey"
    dst.mkdir(parents=True, exist_ok=True)
    wide = {}
    meta = {"participant_id": {"Description": "Participant identifier"}}
    for f in sorted(src.glob("effort_survey_*.csv")):
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        # First survey-text row holds {"Q0": subject number, "Q1": participant-pool ID}. Drop Q1.
        for i in d.index[d["trial_type"] == "survey-text"]:
            r = json.loads(d.at[i, "response"])
            r.pop("Q1", None) if set(r) == {"Q0", "Q1"} else None
            d.at[i, "response"] = json.dumps(r, separators=(",", ":"))
        assert not d["response"].str.contains(r"\b12\d{4}\b").any(), f"pool ID left in {f.name}"
        d.to_csv(dst / f.name, index=False)

        sub = f.stem.split("_")[-1]
        row = {}
        for _, r in d[d["trial_type"] == "survey-slider"].iterrows():
            qs, resp = json.loads(r["questions"]), json.loads(r["response"])
            kind = "effort" if any("Effort" in t for t in qs[0]["ticks"]) else "difficulty"
            for k, q in enumerate(qs):
                col = f"{kind}_q{k + 1:02d}"
                row[col] = int(resp[f"Q{k}"])
                meta.setdefault(col, {"Description": f"{kind.capitalize()} rating: {q['prompt'].strip()}",
                                      "Units": "1-15 slider"})
        wide[f"sub-{sub}"] = row
    ph = pd.DataFrame.from_dict(wide, orient="index").rename_axis("participant_id").reset_index()
    (a.out / "phenotype").mkdir(exist_ok=True)
    ph.to_csv(a.out / "phenotype" / "effort_survey.tsv", sep="\t", index=False, na_rep="n/a")
    meta["MeasurementToolMetadata"] = {"Description": "Post-session difficulty and effort ratings "
                                       "(jsPsych survey, experiment/survey/effort-survey.html). Items "
                                       "containing ATTENTION CHECK are attention checks."}
    wjson(a.out / "phenotype" / "effort_survey.json", meta)
    print(f"survey done ({len(wide)} subjects)")


# ── eeg ─────────────────────────────────────────────────────────────────────
EEG_FILES = ["eeg.eeg", "eeg.vhdr", "eeg.vmrk", "channels.tsv", "eeg.json", "events.tsv"]


def step_eeg(a, sub):
    s, d = a.src / f"sub-{sub}" / "eeg", a.out / f"sub-{sub}" / "eeg"
    d.mkdir(parents=True, exist_ok=True)
    for suf in EEG_FILES:
        f = s / f"sub-{sub}_task-{TASK}_{suf}"
        copy_if_needed(f, d / f.name, a.force)
    for f in s.glob(f"sub-{sub}_space-*"):
        copy_if_needed(f, d / f.name, a.force)


# ── beh ─────────────────────────────────────────────────────────────────────
DROP_BEH = ["participant", "session", "date", "timestamp", "test_color.1"]


def step_beh(a, sub):
    f = a.src / f"sub-{sub}" / "beh" / f"sub-{sub}_task-{TASK}_beh.tsv"
    if not f.exists():
        return
    d = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
    assert (d["test_color"] == d["test_color.1"]).all(), "test_color.1 is not a duplicate"
    d = d.rename(columns={d.columns[0]: "trial_index"}).drop(columns=DROP_BEH)
    d = d.replace("", "n/a")
    out = a.out / f"sub-{sub}" / "beh" / f.name
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, sep="\t", index=False)


BEH_SIDECAR = {
    "TaskName": TASK,
    "TaskDescription": "Visual change detection (dot cloud and split disc tasks); see README.md",
    "trial_index": {"Description": "Row index in the original trial log"},
    "trial_number": {"Description": "Trial counter within the session"},
    "block_number": {"Description": "Block counter"},
    "block_type": {"Description": "Task", "Levels": {"dotcloud": "dot cloud task",
                                                      "conjunction": "split disc task"}},
    "block_condition": {"Description": "Block condition (effort level; see experiment/task/README.md)"},
    "is_practice": {"Description": "Practice trial"},
    "trial_exp": {"Description": "Condition string; also the EEG event name of the sample-array onset"},
    "set_size": {"Description": "Number of to-be-remembered items (1 or 2)"},
    "change": {"Description": "Whether the probed item changed"},
    "change_type": {"Description": "Type of change on change trials"},
    "response": {"Description": "Key pressed (z = same, / = different)"},
    "rt": {"Description": "Response time from test onset", "Units": "s"},
    "accuracy": {"Description": "Correct response"},
    "correct_response": {"Description": "Correct key"},
    "rejected": {"Description": "Trial interrupted online for an eye movement or blink and requeued"},
    "test_color": {"Description": "Color of the probed item"},
}


# ── eye tracking ────────────────────────────────────────────────────────────
def parse_asc(path: Path):
    """Return (samples DataFrame [t, xL, yL, pL, xR, yR, pR], events dict per eye)."""
    import io
    samp, ev = [], {"L": [], "R": []}
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            c = line[:1]
            if c.isdigit():
                samp.append(line)
            elif line.startswith("MSG"):
                rest = line[3:].strip().split(maxsplit=1)
                t, msg = int(rest[0]), (rest[1] if len(rest) > 1 else "")
                for e in ("L", "R"):
                    ev[e].append((t, "n/a", "n/a", msg))
            elif line.startswith(("EFIX", "ESACC", "EBLINK")):
                p = line.split()
                kind = {"EFIX": "fixation", "ESACC": "saccade", "EBLINK": "blink"}[p[0]]
                ev[p[1]].append((int(p[2]), int(p[4]), kind, "n/a"))
    df = pd.read_csv(io.StringIO("".join(samp)), sep=r"\s+", header=None, usecols=range(7),
                     na_values=["."], engine="c")
    return df, ev


def step_eyetrack(a, sub):
    asc = a.src / f"sub-{sub}" / "eyetracking" / f"sub-{sub}_task-{TASK}_eyetracking.asc"
    d = a.out / f"sub-{sub}" / "eeg"
    stem = f"sub-{sub}_task-{TASK}"
    done = all((d / f"{stem}_recording-eye{k}_{x}").exists() for k in (1, 2)
               for x in ("physio.tsv.gz", "physioevents.tsv.gz"))
    if done and not a.force:
        return
    samples, events = parse_asc(asc)
    src_json = json.loads((asc.parent / f"{stem}_eyetracking.json").read_text())

    # StartTime: align the first fixation_onset trigger in the EEG and eye-tracking event logs
    eeg_ev = pd.read_csv(a.src / f"sub-{sub}" / "eeg" / f"{stem}_events.tsv", sep="\t")
    et_ev = pd.read_csv(asc.parent / f"{stem}_events.tsv", sep="\t")
    start_time = float(eeg_ev.loc[eeg_ev.value == 1, "onset"].iloc[0]
                       - et_ev.loc[et_ev.value == 1, "onset"].iloc[0])

    d.mkdir(parents=True, exist_ok=True)
    for k, (eye, cols) in enumerate((("left", [1, 2, 3]), ("right", [4, 5, 6])), start=1):
        out = d / f"{stem}_recording-eye{k}_physio.tsv.gz"
        df = samples[[0, *cols]].copy()
        df[0] = df[0].astype("int64")
        part = out.with_name(out.name + ".partial")
        with gz_text(part) as fh:
            df.to_csv(fh, sep="\t", header=False, index=False, na_rep="n/a", float_format="%.1f")
        part.replace(out)
        wjson(out.with_name(out.name.replace(".tsv.gz", ".json")), {
            "SamplingFrequency": 1000,
            "StartTime": round(start_time, 3),
            "Columns": ["timestamp", "x_coordinate", "y_coordinate", "pupil_size"],
            "timestamp": {"Description": "EyeLink clock", "Units": "ms"},
            "x_coordinate": {"Description": "Horizontal gaze position on screen", "Units": "pixel"},
            "y_coordinate": {"Description": "Vertical gaze position on screen", "Units": "pixel"},
            "pupil_size": {"Description": "Pupil area as reported by the EyeLink (0 while tracking is lost)",
                           "Units": "arbitrary"},
            "PhysioType": "eyetrack",
            "RecordedEye": eye,
            "SampleCoordinateSystem": "gaze-on-screen",
            "SampleCoordinateUnits": "pixel",
            "EnvironmentCoordinates": "top-left",
            "Manufacturer": "SR Research",
            "ManufacturersModelName": "EyeLink 1000 Plus",
            "SoftwareVersions": "EYELINK II CL v5.15",
            "EyeTrackingMethod": "P-CR",
            "CalibrationType": src_json.get("CalibrationType", "HV9"),
            "RawDataFilters": "EyeLink heuristic filter level 2",
            "PupilFitMethod": "centroid",
            "Description": ("Recorded only during trials (each trial is a separate EyeLink recording "
                            "block), so timestamps are discontinuous between trials. StartTime aligns the "
                            "first sample to the EEG recording via the first fixation-onset trigger and "
                            "is approximate (no drift correction between clocks)."),
        })
        evs = pd.DataFrame(events["L" if k == 1 else "R"], columns=["onset", "duration", "trial_type", "message"])
        evs["duration"] = [x if x == "n/a" else round(x / 1000, 3) for x in evs["duration"]]
        out_ev = d / f"{stem}_recording-eye{k}_physioevents.tsv.gz"
        with gz_text(out_ev) as fh:
            evs.sort_values("onset", kind="stable").to_csv(fh, sep="\t", header=False, index=False)
        wjson(out_ev.with_name(out_ev.name.replace(".tsv.gz", ".json")), {
            "Columns": ["onset", "duration", "trial_type", "message"],
            "OnsetSource": "timestamp",
            "Description": "EyeLink parser events (fixations, saccades, blinks) for this eye, and all "
                           "EyeLink messages (SYNC <code> mirrors the EEG trigger codes).",
            "onset": {"Description": "EyeLink clock", "Units": "ms"},
            "duration": {"Description": "Event duration", "Units": "s"},
            "trial_type": {"Levels": {"fixation": "fixation", "saccade": "saccade", "blink": "blink"}},
            "message": {"Description": "EyeLink message text"},
        })


# ── derivatives ─────────────────────────────────────────────────────────────
DERIV_FILES = ["eeg.json", "electrodes.tsv", "events.json", "events.tsv", "artifacts.tsv",
               "rejection_flags.npy", "review_status.npy"]


def step_derivatives(a, sub):
    import mne
    if sub in EXCLUDED:
        return
    s = a.src / "derivatives" / f"sub-{sub}" / "eeg"
    d = a.out / "derivatives" / f"sub-{sub}" / "eeg"
    d.mkdir(parents=True, exist_ok=True)
    stem = f"sub-{sub}_task-{TASK}_desc-preprocessed"
    for suf in DERIV_FILES:
        copy_if_needed(s / f"{stem}_{suf}", d / f"{stem}_{suf}", a.force)
    out = d / f"{stem}_eeg.fif"
    if out.exists() and not a.force:
        return
    ep = mne.read_epochs(s / f"{stem}_eeg.fif", preload=True, verbose="error")
    arr = np.load(s / f"{stem}_eeg.npy")
    assert arr.shape == ep._data.shape and np.allclose(arr, ep._data, rtol=1e-6, equal_nan=True)
    ep._data = arr                                   # exact analysis array, float64
    tmp = out.with_name(out.name.replace("_eeg.fif", "_eeg.partial.fif"))
    ep.save(tmp, fmt="double", overwrite=True, verbose="error")
    back = mne.read_epochs(tmp, preload=True, verbose="error").get_data(copy=True)
    # MNE stores data with a per-channel calibration factor, so the round trip is exact to
    # machine precision (<= 1 ulp, relative error ~2e-16) rather than bit-identical.
    assert np.allclose(back, arr, rtol=1e-12, atol=0, equal_nan=True), f"sub-{sub}: round trip failed"
    tmp.replace(out)                                 # only a verified file gets the final name


def step_derivatives_toplevel(a):
    wjson(a.out / "derivatives" / "dataset_description.json", {
        "Name": "BODHI preprocessed epochs",
        "BIDSVersion": "1.10.0",
        "DatasetType": "derivative",
        "License": "CC0",
        "Authors": AUTHORS,
        "GeneratedBy": [{"Name": "pypeline (BODHI preprocessing)", "CodeURL": CODE_URL,
                         "Description": "preprocessing/ in the code repository"}],
        "SourceDatasets": [{"URL": "../"}],
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=REPO.parent / "bids")
    ap.add_argument("--survey", type=Path, default=REPO.parent / "effort-survey")
    ap.add_argument("--out", type=Path, default=REPO.parent / "bids-release")
    ap.add_argument("--steps", nargs="+",
                    default=["toplevel", "survey", "eeg", "beh", "eyetrack", "derivatives"])
    ap.add_argument("--subjects", nargs="+", default=ALL_SUBS)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    if "toplevel" in a.steps:
        step_toplevel(a)
    if "survey" in a.steps:
        step_survey(a)
    if "beh" in a.steps:
        wjson(a.out / f"task-{TASK}_beh.json", BEH_SIDECAR)
    if "derivatives" in a.steps:
        step_derivatives_toplevel(a)
    per_sub = [s for s in ("eeg", "beh", "eyetrack", "derivatives") if s in a.steps]
    for sub in a.subjects:
        for step in per_sub:
            globals()[f"step_{step}"](a, sub)
        if per_sub:
            print(f"sub-{sub}: {', '.join(per_sub)} done", flush=True)


if __name__ == "__main__":
    main()
