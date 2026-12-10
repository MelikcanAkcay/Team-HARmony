"""Cut synchronized recordings into fixed-length, labeled windows for model training.

Instead of cutting activities first and then windowing each segment, this module
slides fixed windows over the *whole* synchronized recording
(`data/event/data/<trial_id>.csv`) and labels each window from the activity
labels. This is to give all activites the same length.

Input:
    data/event/data/<trial_id>.csv      synchronized sensor data (50 Hz, time_s = 0 at sync_flip)
    data/raw/<trial_id>/<trial_id>_labels.csv   activity labels (shift with
                                                event_exporter.shift_times_to_sync_flip)

Output (suggested):
    data/processed/windows/<trial_id>_w<window_ms>_s<step_ms>.npz
        X     float32 array, shape (n_windows, window_samples, n_channels)
        y     str array,     shape (n_windows,)
        meta  per-window info (trial_id, subject, start_s, end_s, label_fraction)
"""

from curses import meta
from curses import meta
from itertools import combinations
from os import times
from pathlib import Path

from matplotlib.pylab import normal
import numpy as np
import pandas as pd

from collections import Counter
from event_exporter import find_labels_csv, shift_times_to_sync_flip
from syncronizer import DEFAULT_JOINTS

SAMPLE_RATE_HZ = 50.0
TIME_COL = "time_s"
NULL_LABEL = "null"

# Labels that are events (points in time), not activities, and must not become classes.
EVENT_LABELS = ("sync_flip", "sync_flip_back", "sit_down", "stand_up")

#Falls ein Fenster sowohl drinking als auch sitting enthält, bekommt es das Label drinking
#vielleicht später gucken ob sitting als prio nicht besser wäre TODO
OVERLAP_LABEL = "drinking"

MODALITIES = ("acc", "gyro")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load_synced_recording(
    trial_id: str,
    event_data_dir: str | Path = "data/event/data",
) -> pd.DataFrame:
    """Load the synchronized full recording of one trial.

    Returns a DataFrame with `time_s` plus all sensor channels
    (`<joint>_<acc|gyro>_<axis>_<unit>`), sorted by time.

    TODO:
        - read `<event_data_dir>/<trial_id>.csv`
        - check that the sample rate is SAMPLE_RATE_HZ (diff of time_s)
    """

    synched_recording = pd.read_csv(Path(event_data_dir) / f"{trial_id}.csv")

    ## Suche nach großen Zeitlücken
    time_diffs = np.diff(synched_recording[TIME_COL])
    if not np.allclose(time_diffs, 1.0 / SAMPLE_RATE_HZ):
        raise ValueError(f"{trial_id}: Recording ist nicht {SAMPLE_RATE_HZ} Hz synchronisiert.")

    return synched_recording


def load_activity_labels(
    trial_id: str,
    data_root: str | Path = "data/raw",
) -> pd.DataFrame:
    """Load the activity labels of one trial on the same time base as the recording.

    Returns one row per activity with columns: label, start_s, end_s, subject.

    TODO:
        - find the file with `find_labels_csv(trial_id, data_root)`
        - shift times with `shift_times_to_sync_flip` (time 0 = first sync_flip)
        - keep only rows with type == "activity" (drop EVENT_LABELS)
        - drop rows without start_s / end_s
    """

    events = shift_times_to_sync_flip(pd.read_csv(find_labels_csv(trial_id, data_root=data_root)))  # Lade die Labels aus data/raw
    activity_labels = events[events["type"] == "activity"].copy()                                   # Verwerfe alle events
    activity_labels = activity_labels.dropna(subset=["start_s", "end_s"])                           # Verwerfe alle Zeilen mit fehlenden Zeitstempeln

    return activity_labels[["label", "start_s", "end_s", "subject"]].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Per-sample labels
# --------------------------------------------------------------------------- #

def build_sample_labels(
    times: np.ndarray,
    labels: pd.DataFrame,
    null_label: str = NULL_LABEL,
) -> np.ndarray:
    """Assign one label to every sample of the recording.

    Args:
        times: the `time_s` column of the recording.
        labels: output of `load_activity_labels`.
        overlap_priority: labels that overwrite others where activities overlap.
        null_label: label for samples that belong to no activity.

    Returns:
        String array with the same length as `times`.

    TODO:
        - start with an array full of `null_label`
        - write each activity into its [start_s, end_s] range
        - write the high-priority labels last so they win on overlaps
    """

    sample_labels = np.full(len(times), null_label, dtype=object)

    normal = labels[labels["label"] != OVERLAP_LABEL]
    overlap_rows = labels[labels["label"] == OVERLAP_LABEL] #nur drinking

    #hier reihenfolge wichtig, weil drinking in sitting liegt. In fällen woi beides im selben zeitfenster liegt
    #bekommt drinking das label, weil es später in der reihenfolge kommt.
    for row in normal.itertuples():
        after_start = times >= row.start_s          # True ab Beginn der Aktivität
        before_end = times < row.end_s              # True bis ende
        in_activity = after_start & before_end      # True nur dazwischen

        sample_labels[in_activity] = row.label

    for row in overlap_rows.itertuples():
        after_start = times >= row.start_s          # True ab Beginn der Aktivität
        before_end = times < row.end_s              # True bis ende
        in_activity = after_start & before_end      # True nur dazwischen

        sample_labels[in_activity] = row.label

    return sample_labels


# --------------------------------------------------------------------------- #
# Windowing
# --------------------------------------------------------------------------- #

def window_indices(
    n_samples: int,
    window_s: float,    #wie lange das Fenster ist
    step_s: float,      # wie viel puffer zwischen den fentern ist. bei window_s=1 und step_s=0.5 hat man überlappende fenster
    sample_rate_hz: float = SAMPLE_RATE_HZ,
) -> list[tuple[int, int]]:
    """Return (start_idx, end_idx) pairs of all full windows in a recording.

    `end_idx` is exclusive. Incomplete windows at the end are dropped,
    never padded.

    TODO:
        - convert window_s and step_s to sample counts
        - step through the recording
    """

    window_samples = int(round(window_s * sample_rate_hz))   # 1.0 s * 50 Hz = 50
    step_samples = int(round(step_s * sample_rate_hz))       # 0.5 s * 50 Hz = 25

    last_start = n_samples - window_samples                  # letzte stelle wo noch ein window_s großes fenster reinpasst

    windows = []
    for start in range(0, last_start, step_samples):
        end = start + window_samples
        windows.append((start, end))

    return windows
    


def label_window(
    window_labels: np.ndarray,          # ein fenster von build_sample_labels also die labels der einzelnen samples im fenster
    min_fraction: float = 0.5,          # wie groß der anteil einer aktivität im fenster sein muss, damit das fenster als dieses gelabeled wird
) -> tuple[str | None, float]:
    """Decide the label of one window from its per-sample labels.

    Args:
        window_labels: the slice of `build_sample_labels` covered by the window.
        min_fraction: the most common label must cover at least this share
            of the window, otherwise the window is discarded.

    Returns:
        (label, fraction). label is None if the window should be discarded.

    TODO:
        - find the most common label and its share of the window
        - return None if the share is below `min_fraction`
    """

    counts = Counter(window_labels)
    null_count = counts.pop(NULL_LABEL, 0)      # null herausnehmen und merken

    if counts:
        label, count = counts.most_common(1)[0]
        fraction = count / len(window_labels)
        if fraction >= min_fraction:
            return label, fraction

    null_fraction = null_count / len(window_labels)
    if null_fraction >= min_fraction:
        return NULL_LABEL, null_fraction

    return None, null_fraction
    


def window_trial(
    recording: pd.DataFrame,
    sample_labels: np.ndarray,
    window_s: float = 1.0,
    step_s: float = 0.5,
    min_fraction: float = 0.5,
    keep_null: bool = False,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Cut one synchronized recording into labeled windows.

    Returns:
        X: float32 array (n_windows, window_samples, n_channels), without `time_s`
        y: str array (n_windows,)
        meta: DataFrame with start_s, end_s, label_fraction per window

    TODO:
        - loop over `window_indices`
        - label each window with `label_window`
        - skip discarded windows, and null windows unless `keep_null`
        - never put `time_s` into X (it would leak the protocol position)
    """
    times = recording[TIME_COL].to_numpy()
    data = recording.drop(columns=TIME_COL).to_numpy(dtype=np.float32)   # nur Sensorwerte

    windows = []
    window_names = []
    meta_rows = []
    n_skipped_nan = 0

    for start, end in window_indices(len(recording), window_s, step_s):
        label, fraction = label_window(sample_labels[start:end], min_fraction)

        if label is None:                            # kein Label eindeutig genug
            continue
        if label == NULL_LABEL and not keep_null:    # keine Aktivität
            continue

        window = data[start:end]
        if np.isnan(window).any():                   # Fenster verwerfen falls ein NaN in den Werten ist
            n_skipped_nan += 1
            continue

        windows.append(window)
        window_names.append(label)
        meta_rows.append({
            "start_s": times[start],
            "end_s": times[end - 1],
            "label_fraction": fraction,
        })

    if n_skipped_nan:
        print(f"{n_skipped_nan} Fenster wegen NaNs verworfen")
    if not windows:
        raise ValueError("Keine gültigen Fenster gefunden")

    X = np.stack(windows)
    y = np.array(window_names)
    meta = pd.DataFrame(meta_rows)
    return X, y, meta


# --------------------------------------------------------------------------- #
# Sensor combinations
# --------------------------------------------------------------------------- #

def select_channels(
    columns: list[str],
    joints: tuple[str, ...],
    modalities: tuple[str, ...] = MODALITIES,
) -> list[int]:
    """Return the indices of the channels that belong to a sensor combination.

    Used later to train the same model on e.g. ("left_wrist",) vs.
    ("left_wrist", "right_thigh") with only acc or acc + gyro.

    Example:
        select_channels(cols, ("torso",), ("acc",)) -> indices of torso_acc_x/y/z

    TODO:
        - match column names that start with `<joint>_<modality>_`
    """
    indices = []

    for joint in joints:
        for modality in modalities:
            prefix = f"{joint}_{modality}_"
            matches = [i for i, name in enumerate(columns) if name.startswith(prefix)]

            if not matches:
                raise ValueError(f"Keine Spalten für '{prefix}' gefunden")

            indices.extend(matches)

    return sorted(indices)


def all_sensor_combinations(        # 2^4−1 = 15 
    joints: tuple[str, ...] = DEFAULT_JOINTS,
) -> list[tuple[str, ...]]:
    """Return every non-empty combination of joints (15 for 4 sensors).

    TODO:
        - use itertools.combinations for sizes 1..len(joints)
    """
    result = []

    for size in range(1, len(joints) + 1):        # 1, 2, 3, 4 Sensoren
        result.extend(combinations(joints, size))

    return result


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #

def summarize_windows(y: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    """Return the number of windows and mean label_fraction per class.

    Use it to spot classes with too few windows (throw_ball, catch_ball)
    and to decide on window length, class weights or merging classes.

    TODO:
        - group by label, count windows, average label_fraction
    """
    summary = (
        meta.assign(label=y)
        .groupby("label")["label_fraction"]
        .agg(n_windows="count", mean_fraction="mean")
        .sort_values("n_windows", ascending=False)
    )
    return summary.round(2)


# --------------------------------------------------------------------------- #
# Saving / pipeline
# --------------------------------------------------------------------------- #

def save_windows(
    X: np.ndarray,
    y: np.ndarray,
    meta: pd.DataFrame,
    channel_names: list[str],
    out_path: str | Path,
) -> Path:
    """Save the windows of one trial (e.g. as .npz) to `data/processed/windows/`.

    TODO:
        - create the folder
        - store X, y, channel_names and meta (meta as a dict of arrays or a side CSV)
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(out_path, X=X, y=y, channel_names=np.array(channel_names))
    meta.to_csv(out_path.with_suffix(".csv"), index=False)
    return out_path


def process_trial_windows(
    trial_id: str,
    window_s: float = 1.0,
    step_s: float = 0.5,
    min_fraction: float = 0.5,
    keep_null: bool = False,
    out_dir: str | Path = "data/processed/windows",
) -> Path:
    """Run load -> label -> window -> save for one trial.

    TODO:
        - call the functions above in order
        - add trial_id and subject to meta (needed for leave-one-subject-out)
        - name the file like `<trial_id>_w<window_ms>_s<step_ms>.npz`
    """
    recording = load_synced_recording(trial_id)
    labels = load_activity_labels(trial_id)
    sample_labels = build_sample_labels(recording[TIME_COL].to_numpy(), labels)

    X, y, meta = window_trial(
        recording,
        sample_labels,
        window_s=window_s,
        step_s=step_s,
        min_fraction=min_fraction,
        keep_null=keep_null,
    )

    meta.insert(0, "trial_id", trial_id)
    meta.insert(1, "subject", labels["subject"].iloc[0])   # für die Trennung nach Personen
    meta.insert(2, "label", y)

    channel_names = list(recording.drop(columns=TIME_COL).columns)
    file_name = f"{trial_id}_w{round(window_s * 1000)}_s{round(step_s * 1000)}.npz"
    out_path = save_windows(X, y, meta, channel_names, Path(out_dir) / file_name)

    print(f"[{trial_id}] {len(X)} Fenster -> {out_path}")
    print(summarize_windows(y, meta))
    return out_path


def process_all_trial_windows(
    event_data_dir: str | Path = "data/event/data",
    **kwargs,
) -> list[Path]:
    """Run `process_trial_windows` for every recording in `event_data_dir`.

    TODO:
        - trial_id = file name without `.csv`
    """
    out_paths = []
    for csv_path in sorted(Path(event_data_dir).glob("*.csv")):
        out_paths.append(process_trial_windows(csv_path.stem, **kwargs))   # stem = Dateiname ohne .csv

    if not out_paths:
        print(f"Keine Aufnahmen in '{event_data_dir}' gefunden.")
    return out_paths


if __name__ == "__main__":
    # Run from the repo root, after pipeline.py:
    #   py .\src\pre-processing\windowing.py
    process_all_trial_windows()
