"""Dataset loading for UCI HAR and WISDM, matching the windowing described in Table 2.

Both loaders return a Dataset with
    X    float32 [N, C, T]   raw inertial windows
    y    int64   [N]         activity label
    s    int64   [N]         subject id
plus the activity names and the subset of activity classes used for gait episodes.

UCI HAR:  point --root at the folder that contains train/ and test/
          (the one holding 'activity_labels.txt').
WISDM:    point --root at WISDM_ar_v1.1_raw.txt.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

WINDOW = 128
STEP = 64


@dataclass
class Dataset:
    X: np.ndarray            # [N, C, T] float32
    y: np.ndarray            # [N] int64, activity
    s: np.ndarray            # [N] int64, subject
    activities: list          # class names, index == label
    dynamic: list             # activity labels usable for gait episodes
    name: str
    group: np.ndarray = None  # [N] device, body position or trial, where the dataset has one
    pairs: list = None        # (enrol group, query group) pairs that the cross-group test may use

    @property
    def subjects(self):
        return np.unique(self.s)

    def __repr__(self):
        return ("Dataset(%s: N=%d, C=%d, T=%d, subjects=%d, activities=%d)"
                % (self.name, *self.X.shape, len(self.subjects), len(self.activities)))


# --------------------------------------------------------------------------- UCI HAR
_UCI_SIGNALS = ["body_acc_x", "body_acc_y", "body_acc_z",
                "body_gyro_x", "body_gyro_y", "body_gyro_z",
                "total_acc_x", "total_acc_y", "total_acc_z"]

_UCI_ACTS = ["Walking", "Walking_Upstairs", "Walking_Downstairs",
             "Sitting", "Standing", "Laying"]


def load_uci_har(root: str) -> Dataset:
    """Reads the 9-channel Inertial Signals (already 128-sample, 50% overlap windows)."""
    parts = []
    for split in ("train", "test"):
        sig_dir = os.path.join(root, split, "Inertial Signals")
        chans = [np.loadtxt(os.path.join(sig_dir, "%s_%s.txt" % (sig, split)))
                 for sig in _UCI_SIGNALS]
        X = np.stack(chans, axis=1).astype(np.float32)            # [N, 9, 128]
        y = np.loadtxt(os.path.join(root, split, "y_%s.txt" % split)).astype(np.int64) - 1
        s = np.loadtxt(os.path.join(root, split, "subject_%s.txt" % split)).astype(np.int64)
        parts.append((X, y, s))

    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    s = np.concatenate([p[2] for p in parts])
    return Dataset(X, y, s, _UCI_ACTS, [0, 1, 2], "UCI HAR")


# --------------------------------------------------------------------------- WISDM
_WISDM_ACTS = ["Walking", "Jogging", "Upstairs", "Downstairs", "Sitting", "Standing"]


def load_wisdm(path: str) -> Dataset:
    """Parses WISDM_ar_v1.1_raw.txt and segments it into 128-sample windows (step 64).

    Channels are x, y, z and the derived magnitude, i.e. the 4-channel setup in Table 2.
    """
    name_to_idx = {a.lower(): i for i, a in enumerate(_WISDM_ACTS)}
    rows = {}
    with open(path, "r", errors="ignore") as fh:
        for raw in fh:
            raw = raw.strip().rstrip(";")
            if not raw:
                continue
            f = raw.split(",")
            if len(f) < 6:
                continue
            try:
                user, act = int(f[0]), name_to_idx.get(f[1].strip().lower())
                ts = int(f[2])
                xyz = (float(f[3]), float(f[4]), float(f[5].rstrip(";")))
            except ValueError:
                continue
            if act is None:
                continue
            rows.setdefault((user, act), []).append((ts, xyz))

    Xs, ys, ss = [], [], []
    for (user, act), samples in rows.items():
        samples.sort(key=lambda r: r[0])                      # timestamps are unsorted
        arr = np.asarray([r[1] for r in samples], dtype=np.float32)   # [L, 3]
        if len(arr) < WINDOW:
            continue
        mag = np.linalg.norm(arr, axis=1, keepdims=True)
        arr = np.concatenate([arr, mag], axis=1)              # [L, 4]
        for a in range(0, len(arr) - WINDOW + 1, STEP):
            Xs.append(arr[a:a + WINDOW].T)                    # [4, 128]
            ys.append(act)
            ss.append(user)

    X = np.stack(Xs).astype(np.float32)
    return Dataset(X, np.asarray(ys, np.int64), np.asarray(ss, np.int64),
                   _WISDM_ACTS, [0, 1, 2, 3], "WISDM")


# --------------------------------------------------------------------------- synthetic
def load_synthetic(n_subjects=8, per_class=40, C=4, seed=0) -> Dataset:
    """Small fake dataset so the pipeline can be smoke-tested without real data.

    Numbers produced from this are meaningless — it exists only to check the code runs.
    """
    rng = np.random.default_rng(seed)
    acts = ["Walking", "Jogging", "Upstairs", "Downstairs", "Sitting", "Standing"]
    t = np.linspace(0, 1, WINDOW, dtype=np.float32)
    Xs, ys, ss = [], [], []
    for subj in range(n_subjects):
        gait_phase = rng.uniform(0, 2 * np.pi, size=C)         # subject signature
        gait_gain = rng.uniform(0.7, 1.3, size=C)
        for a in range(len(acts)):
            freq = 1.5 + 1.6 * a
            for _ in range(per_class):
                w = np.stack([gait_gain[c] * np.sin(2 * np.pi * freq * t + gait_phase[c])
                              + 0.25 * rng.standard_normal(WINDOW) for c in range(C)])
                Xs.append(w.astype(np.float32))
                ys.append(a)
                ss.append(subj)
    return Dataset(np.stack(Xs), np.asarray(ys, np.int64), np.asarray(ss, np.int64),
                   acts, [0, 1, 2, 3], "SYNTHETIC")


# ----------------------------------------------------------- group datasets, walking first
def _windows(arr, label, subj, group, out, step=STEP):
    for a in range(0, len(arr) - WINDOW + 1, step):
        out.append((arr[a:a + WINDOW].T, label, subj, group))


def _accel_channels(t, xyz, out, label, subj, group, rate=50.0, max_gap=1.0, step=STEP):
    """Resamples one recording to 50 Hz between gaps and adds the magnitude channel, as for WISDM."""
    order = np.argsort(t)
    t, xyz = t[order], xyz[order]
    for seg in np.split(np.arange(len(t)), np.where(np.diff(t) > max_gap)[0] + 1):
        if len(seg) < 2 or t[seg[-1]] - t[seg[0]] < WINDOW / rate:
            continue
        grid = np.arange(t[seg[0]], t[seg[-1]], 1.0 / rate)
        arr = np.stack([np.interp(grid, t[seg], xyz[seg, c]) for c in range(3)], axis=1).astype(np.float32)
        arr = np.concatenate([arr, np.linalg.norm(arr, axis=1, keepdims=True)], axis=1)
        _windows(arr, label, subj, group, out, step)


def _pack(out, acts, dynamic, name, pairs):
    return Dataset(np.stack([o[0] for o in out]).astype(np.float32),
                   np.asarray([o[1] for o in out], np.int64), np.asarray([o[2] for o in out], np.int64),
                   acts, dynamic, name, np.asarray([o[3] for o in out], np.int64), pairs)


def _all_pairs(n):
    return [(a, b) for a in range(n) for b in range(n) if a != b]


_HHAR_ACTS = ["walk", "stairsup", "stairsdown", "sit", "stand"]
_HHAR_MODELS = ["nexus4", "s3", "s3mini", "samsungold"]


def load_hhar(path: str) -> Dataset:
    """HHAR phone accelerometers, from 'Activity recognition exp.zip'. Group: phone model."""
    import zipfile

    import pandas as pd

    users = {}
    out = []
    cols = ["Creation_Time", "x", "y", "z", "User", "Model", "Device", "gt"]
    types = {"x": np.float32, "y": np.float32, "z": np.float32, "User": "category", "Model": "category",
             "Device": "category", "gt": "category"}
    with zipfile.ZipFile(path) as z, z.open("Activity recognition exp/Phones_accelerometer.csv") as fh:
        df = pd.read_csv(fh, usecols=cols, dtype=types)
    df = df[df["gt"].isin(_HHAR_ACTS) & df.Model.isin(_HHAR_MODELS)]
    for (user, model, device, gt), g in df.groupby(["User", "Model", "Device", "gt"], sort=True, observed=True):
        subj = users.setdefault(user, len(users) + 1)
        _accel_channels(g.Creation_Time.to_numpy() / 1e9, g[["x", "y", "z"]].to_numpy(), out,
                        _HHAR_ACTS.index(gt), subj, _HHAR_MODELS.index(model))
    return _pack(out, _HHAR_ACTS, [0, 1, 2], "HHAR", _all_pairs(len(_HHAR_MODELS)))


_RW_ACTS = ["walking", "climbingup", "climbingdown", "sitting", "standing"]
_RW_POSITIONS = ["chest", "forearm", "head", "shin", "thigh", "upperarm", "waist"]


def load_realworld(root: str) -> Dataset:
    """RealWorld (HAR) accelerometers at seven body positions. Group: position."""
    import io
    import re
    import zipfile

    import pandas as pd

    out = []

    def read_zip(z, label, subj):
        for name in z.namelist():
            if name.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(z.read(name))) as inner:
                    read_zip(inner, label, subj)
                continue
            m = re.search(r"_([a-z]+)\.csv$", name)
            if m and m.group(1) in _RW_POSITIONS:
                df = pd.read_csv(io.BytesIO(z.read(name)))
                _accel_channels(df.attr_time.to_numpy() / 1e3, df[["attr_x", "attr_y", "attr_z"]].to_numpy(np.float32),
                                out, label, subj, _RW_POSITIONS.index(m.group(1)), step=WINDOW)      # no overlap, for run time

    for subj in range(1, 16):
        for label, act in enumerate(_RW_ACTS):
            path = os.path.join(root, "proband%d" % subj, "data", "acc_%s_csv.zip" % act)
            with zipfile.ZipFile(path) as z:
                read_zip(z, label, subj)
    return _pack(out, _RW_ACTS, [0, 1, 2], "RealWorld", _all_pairs(len(_RW_POSITIONS)))


_MS_ACTS = {"wlk": 0, "ups": 1, "dws": 2, "jog": 3, "sit": 4, "std": 5}


def load_motionsense(path: str) -> Dataset:
    """MotionSense device motion from archive.zip, channels ordered as for UCI HAR.

    Group 0 is walking trials 7 and 8, group 1 is walking trial 15, and -1 is everything else.
    """
    import io
    import re
    import zipfile

    import pandas as pd

    out = []
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            m = re.search(r"/([a-z]+)_(\d+)/sub_(\d+)\.csv$", name)
            if not m:
                continue
            df = pd.read_csv(io.BytesIO(z.read(name)))
            body = df[["userAcceleration.x", "userAcceleration.y", "userAcceleration.z"]].to_numpy(np.float32)
            gyro = df[["rotationRate.x", "rotationRate.y", "rotationRate.z"]].to_numpy(np.float32)
            grav = df[["gravity.x", "gravity.y", "gravity.z"]].to_numpy(np.float32)
            trial = int(m.group(2))
            group = (0 if trial in (7, 8) else 1) if m.group(1) == "wlk" else -1
            _windows(np.concatenate([body, gyro, body + grav], axis=1), _MS_ACTS[m.group(1)], int(m.group(3)), group, out)
    return _pack(out, list(_MS_ACTS), [0, 1, 2, 3], "MotionSense", [(0, 1)])


_SGRD_STEP = 32      # step 64 leaves 5 of 390 participants with the 52 windows the other datasets need


def load_sgrd(path: str) -> Dataset:
    """SGRD-390 (Abdulrahman et al., 2026): 390 participants, 10 hand-held walks each, Galaxy A53, 30 Hz.

    Accelerometer and gyroscope (columns 0-2 and 6-8 of accx..gyz), no magnetometer, 128-sample windows at
    step 32 within each walk. Group: 0 for a participant's walks ranked 1-5, 1 for 6-10, ranked by the
    trial number in the file name (evaluation_protocol.md, "SGRD-390"); files without one rank last, by
    name. File names hold first names, so participants are numbered 1-390 in folder order and neither a
    name nor a folder code is kept or printed.
    """
    import io
    import re
    import zipfile

    import pandas as pd

    def trial(fname):
        seg = fname.split("_")
        m = re.search(r"(\d+)$", seg[0])
        if m:
            return int(m.group(1))
        return int(seg[1]) if len(seg) > 2 and seg[1].isdigit() else None

    out = []
    with zipfile.ZipFile(path) as z:
        files = {}
        for n in z.namelist():
            p = n.split("/")
            if len(p) == 5 and p[2].lower().startswith("all_sensor") and p[4].lower().endswith(".csv") \
                    and not p[4].startswith(".~lock"):
                files.setdefault(p[3], []).append(n)
        for subj, code in enumerate(sorted(files), start=1):
            ranked = sorted(files[code], key=lambda n: (trial(n.split("/")[-1]) is None,
                                                        trial(n.split("/")[-1]) or 0, n))
            for rank, n in enumerate(ranked, start=1):
                arr = pd.read_csv(io.BytesIO(z.read(n)), usecols=[0, 1, 2, 6, 7, 8]).to_numpy(np.float32)
                _windows(arr, 0, subj, 0 if rank <= 5 else 1, out, step=_SGRD_STEP)
    return _pack(out, ["walking"], [0], "SGRD-390", [(0, 1)])


_WISDM19_CODES = "ABCDEFGHIJKLMOPQRS"
_WISDM19_ACTS = ["walking", "jogging", "stairs", "sitting", "standing", "typing", "teeth", "soup", "chips", "pasta",
                 "drinking", "sandwich", "kicking", "catch", "dribbling", "writing", "clapping", "folding"]


def load_wisdm19(path: str) -> Dataset:
    """WISDM Smartphone and Smartwatch Activity and Biometrics Dataset (Weiss et al., 2019; UCI repository 507):
    51 subjects (1600-1650), 18 activities of 3 minutes each, phone in the pocket, 20 Hz. path is the repository's
    zip, which holds wisdm-dataset.zip; only raw/phone/accel and raw/phone/gyro are read, nothing is extracted.

    Each (subject, activity) recording: both sensors sorted by time, duplicate timestamps dropped, and resampled
    by linear interpolation onto a common 20 Hz grid over the span both sensors cover (the raw intervals vary
    between 20 and 50 ms and the two sensors start up to a second apart). Channels: accelerometer x, y, z and
    gyroscope x, y, z. 128-sample windows (6.4 s) at step 64 within a recording; a subject's recordings are taken
    in the order they were made (by start time), so the chronological split of the protocol follows recording
    order. Dynamic activities: walking, jogging, stairs. Labels follow _WISDM19_ACTS (walking is 0)."""
    import io
    import zipfile

    rate = 20.0
    with zipfile.ZipFile(path) as outer:
        inner = zipfile.ZipFile(io.BytesIO(outer.read("wisdm-dataset.zip")))
        data = {}
        for sensor in ("accel", "gyro"):
            for n in inner.namelist():
                if "/raw/phone/%s/" % sensor not in n or not n.endswith(".txt"):
                    continue
                for line in inner.read(n).decode("latin-1").splitlines():
                    p = line.strip().rstrip(";").split(",")
                    if len(p) < 6 or p[1] not in _WISDM19_CODES:
                        continue
                    try:
                        rec = (int(p[2]), float(p[3]), float(p[4]), float(p[5]))
                    except ValueError:
                        continue
                    data.setdefault((int(p[0]), p[1], sensor), []).append(rec)
    recs = []
    for (subj, code, sensor) in list(data):
        if sensor != "accel" or (subj, code, "gyro") not in data:
            continue
        streams = []
        for s in ("accel", "gyro"):
            a = np.asarray(data[(subj, code, s)], dtype=np.float64)
            a = a[np.argsort(a[:, 0], kind="stable")]
            a = a[np.concatenate([[True], np.diff(a[:, 0]) > 0])]
            streams.append(a)
        t0 = max(st[0, 0] for st in streams) / 1e9
        t1 = min(st[-1, 0] for st in streams) / 1e9
        if t1 - t0 < WINDOW / rate:
            continue
        grid = np.arange(t0, t1, 1.0 / rate)
        arr = np.stack([np.interp(grid, st[:, 0] / 1e9, st[:, c]) for st in streams for c in (1, 2, 3)],
                       axis=1).astype(np.float32)
        recs.append((subj, t0, _WISDM19_CODES.index(code), arr))
    out = []
    for subj, _, label, arr in sorted(recs, key=lambda r: (r[0], r[1])):
        _windows(arr, label, subj, 0, out)
    return _pack(out, _WISDM19_ACTS, [0, 1, 2], "WISDM-2019", [])


_SLOW = {"hhar": load_hhar, "realworld": load_realworld, "motionsense": load_motionsense, "sgrd": load_sgrd,
         "wisdm19": load_wisdm19}


def load(dataset: str, root: str | None) -> Dataset:
    if dataset == "uci":
        return load_uci_har(root)
    if dataset == "wisdm":
        return load_wisdm(root)
    if dataset in _SLOW:
        cache = os.path.join("results_audit", "cache_%s.npz" % dataset)
        if os.path.exists(cache):
            c = np.load(cache, allow_pickle=True)
            return Dataset(c["X"], c["y"], c["s"], list(c["activities"]), [int(i) for i in c["dynamic"]], str(c["name"]),
                           c["group"], [tuple(int(v) for v in p) for p in c["pairs"]])
        ds = _SLOW[dataset](root)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, X=ds.X, y=ds.y, s=ds.s, activities=ds.activities, dynamic=ds.dynamic, name=ds.name,
                 group=ds.group, pairs=ds.pairs)
        return ds
    if dataset == "synthetic":
        return load_synthetic()
    raise ValueError("unknown dataset: %s" % dataset)


def standardize(X_fit: np.ndarray, *arrays):
    """Channel-wise z-scoring with statistics taken from the meta-training pool only."""
    mu = X_fit.mean(axis=(0, 2), keepdims=True)
    sd = X_fit.std(axis=(0, 2), keepdims=True) + 1e-6
    return tuple((a - mu) / sd for a in (X_fit,) + arrays)
