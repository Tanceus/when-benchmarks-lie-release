"""
Repair external datasets for the Parkinson's severity classification pipeline.

Problem 1: Extract Sakar corpus (RAR) or fall back to Oxford UCI parkinsons.data.
Problem 2: Build a second external corpus with all 13 shared voice features.
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

UCI_TELEMONITORING = DATA_DIR / "uci_parkinsons.csv"
SAKAR_RAR = DATA_DIR / "sakar_ucidownload.rar"
SAKAR_EXTRACT_DIR = DATA_DIR / "sakar_extracted"
OXFORD_OUT = DATA_DIR / "oxford_external.csv"
EXT1_OUT = DATA_DIR / "external_dataset_1.csv"
EXT2_OUT = DATA_DIR / "external_dataset_2.csv"
SAKAR_OUT = DATA_DIR / "sakar_external.csv"

KAGGLE_DIRS = [
    DATA_DIR / "kaggle_download",
    DATA_DIR / "kaggle_parkinsons",
]

SHARED_13 = [
    "Jitter(%)",
    "Jitter(Abs)",
    "Jitter:RAP",
    "Jitter:PPQ5",
    "Jitter:DDP",
    "Shimmer",
    "Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "Shimmer:APQ11",
    "Shimmer:DDA",
    "NHR",
    "HNR",
]

OXFORD_COLUMN_MAP = {
    "MDVP:Jitter(%)": "Jitter(%)",
    "MDVP:Jitter(Abs)": "Jitter(Abs)",
    "MDVP:RAP": "Jitter:RAP",
    "MDVP:PPQ": "Jitter:PPQ5",
    "Jitter:DDP": "Jitter:DDP",
    "MDVP:Shimmer": "Shimmer",
    "MDVP:Shimmer(dB)": "Shimmer(dB)",
    "Shimmer:APQ3": "Shimmer:APQ3",
    "Shimmer:APQ5": "Shimmer:APQ5",
    "MDVP:APQ": "Shimmer:APQ11",
    "Shimmer:DDA": "Shimmer:DDA",
    "NHR": "NHR",
    "HNR": "HNR",
}

SAKAR_COLUMN_MAP = {
    "locPctJitter": "Jitter(%)",
    "locAbsJitter": "Jitter(Abs)",
    "rapJitter": "Jitter:RAP",
    "ppq5Jitter": "Jitter:PPQ5",
    "ddpJitter": "Jitter:DDP",
    "locShimmer": "Shimmer",
    "locDbShimmer": "Shimmer(dB)",
    "apq3Shimmer": "Shimmer:APQ3",
    "apq5Shimmer": "Shimmer:APQ5",
    "apq11Shimmer": "Shimmer:APQ11",
    "ddaShimmer": "Shimmer:DDA",
    "meanNoiseToHarmHarmonicity": "NHR",
    "meanHarmToNoiseHarmonicity": "HNR",
}

SAKAR_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00301/pd_speech_features.csv",
    "https://archive.ics.uci.edu/static/public/301/parkinsons+disease+classification.zip",
]

OXFORD_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data"
)

JITTER_COLS = {
    "Jitter(%)",
    "Jitter(Abs)",
    "Jitter:RAP",
    "Jitter:PPQ5",
    "Jitter:DDP",
}
SHIMMER_COLS = {
    "Shimmer",
    "Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "Shimmer:APQ11",
    "Shimmer:DDA",
}


@dataclass
class DatasetResult:
    ok: bool
    path: Optional[Path] = None
    source: str = ""
    nrows: int = 0
    error: Optional[str] = None


def _banner(title: str) -> None:
    bar = "=" * 50
    print(f"\n{bar}\n{title}\n{bar}")


def _safe_print(text: str) -> None:
    try:
        print(text)
    except UnicodeEncodeError:
        print(
            text.replace("\u2713", "OK")
            .replace("\u2717", "FAIL")
            .replace("\u26a0", "WARN")
            .replace("\u2500", "-")
            .replace("\u2550", "=")
        )


def _pip_install(pkg: str) -> None:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-input", "-U", pkg],
        capture_output=True,
        text=True,
    )


def _ensure_packages() -> None:
    for pkg in ("pandas", "numpy", "requests", "patool", "rarfile", "ucimlrepo", "scikit-learn"):
        try:
            __import__(pkg.replace("-", "_") if pkg == "scikit-learn" else pkg)
        except ImportError:
            print(f"Installing {pkg}...")
            _pip_install(pkg)


def _download(url: str, dest: Path) -> bool:
    import requests

    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(url, stream=True, timeout=120) as r:
            if r.status_code != 200:
                print(f"  HTTP {r.status_code}: {url}")
                return False
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  Download failed: {e}")
        return False


def _load_csv(path: Path):
    import pandas as pd

    for kwargs in (
        {},
        {"encoding": "latin-1"},
        {"skiprows": 1},
        {"skiprows": 1, "encoding": "latin-1"},
        {"header": 1},
    ):
        try:
            return pd.read_csv(path, **kwargs)
        except Exception:  # noqa: BLE001
            continue
    return pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")


def _build_13_plus_severity(df, column_map: Dict[str, str], label_col: str) -> Optional["object"]:
    import pandas as pd

    rename = {k: v for k, v in column_map.items() if k in df.columns}
    if len(rename) < len(SHARED_13):
        missing = [c for c in column_map if c not in df.columns]
        print(f"  Missing mapped columns ({len(missing)}): {missing[:8]}...")
        return None

    out = df[list(rename.keys()) + ([label_col] if label_col in df.columns else [])].copy()
    out = out.rename(columns=rename)
    if label_col in df.columns:
        out["severity"] = out[label_col].astype(int)
        out = out.drop(columns=[label_col], errors="ignore")
    elif "severity" not in out.columns:
        return None

    for col in SHARED_13:
        if col not in out.columns:
            return None

    return out[SHARED_13 + ["severity"]]


def _verify_13(df) -> bool:
    return list(df.columns) == SHARED_13 + ["severity"]


def _extract_rar(rar_path: Path, out_dir: Path) -> Optional[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Try patool first (works without unrar on many Windows setups).
    try:
        import patoolib

        patoolib.extract_archive(str(rar_path), outdir=str(out_dir), verbosity=-1)
        csvs = sorted(out_dir.rglob("*.csv"))
        if csvs:
            print(f"  Extracted via patoolib: {csvs[0].name}")
            return csvs[0]
    except Exception as e:  # noqa: BLE001
        print(f"  patoolib extraction failed: {e}")

    try:
        import rarfile

        with rarfile.RarFile(rar_path) as rf:
            rf.extractall(out_dir)
        csvs = sorted(out_dir.rglob("*.csv"))
        if csvs:
            print(f"  Extracted via rarfile: {csvs[0].name}")
            return csvs[0]
    except Exception as e:  # noqa: BLE001
        print(f"  rarfile extraction failed: {e}")

    return None


def _load_sakar_csv(path: Path):
    df = _load_csv(path)
    # pd_speech_features.csv has a junk first row; real header is often row 1.
    if "locPctJitter" not in df.columns and len(df.columns) > 50:
        df = _load_csv(path)  # retry with skiprows handled in _load_csv
    if "locPctJitter" not in df.columns:
        import pandas as pd

        raw = pd.read_csv(path, header=1, low_memory=False)
        df = raw
    return df


def _try_sakar_from_urls() -> Optional[Path]:
    for i, url in enumerate(SAKAR_URLS, 1):
        print(f"  Sakar URL {i}: {url}")
        if url.endswith(".csv"):
            dest = DATA_DIR / "pd_speech_features.csv"
            if _download(url, dest):
                return dest
        elif url.endswith(".zip"):
            dest = DATA_DIR / "sakar_301.zip"
            if _download(url, dest):
                try:
                    with zipfile.ZipFile(dest, "r") as zf:
                        zf.extractall(SAKAR_EXTRACT_DIR)
                    csvs = sorted(SAKAR_EXTRACT_DIR.rglob("*.csv"))
                    if csvs:
                        return csvs[0]
                except Exception as e:  # noqa: BLE001
                    print(f"  ZIP extract failed: {e}")
    return None


def _try_sakar_ucimlrepo() -> Optional[Path]:
    print("  Trying ucimlrepo fetch_ucirepo(id=301)...")
    try:
        from ucimlrepo import fetch_ucirepo

        ds = fetch_ucirepo(id=301)
        import pandas as pd

        X = ds.data.features
        y = ds.data.targets
        if X is not None and y is not None:
            df = pd.concat([X, y], axis=1)
            dest = DATA_DIR / "sakar_ucimlrepo_301.csv"
            df.to_csv(dest, index=False)
            return dest
    except Exception as e:  # noqa: BLE001
        print(f"  ucimlrepo failed: {e}")
    return None


def _load_oxford(path: Optional[Path] = None) -> "object":
    import pandas as pd

    if path is None:
        path = DATA_DIR / "parkinsons.data"
    if not path.exists():
        print(f"  Downloading Oxford dataset from UCI...")
        _download(OXFORD_URL, path)
    df = pd.read_csv(path)
    return _build_13_plus_severity(df, OXFORD_COLUMN_MAP, "status")


def _subject_key(name: str) -> str:
    # phon_R01_S01_1 -> phon_R01_S01
    m = re.match(r"(.+)_\d+$", str(name))
    return m.group(1) if m else str(name)


def _oxford_complement_split(parity: int) -> "object":
    """Split Oxford rows by subject hash so External 1 and 2 do not overlap."""
    oxford_path = DATA_DIR / "parkinsons.data"
    if not oxford_path.exists():
        kaggle_copy = DATA_DIR / "kaggle_download" / "parkinsons.data"
        if kaggle_copy.exists():
            shutil.copy(kaggle_copy, oxford_path)
        else:
            _download(OXFORD_URL, oxford_path)

    raw = _load_csv(oxford_path)
    mapped = _build_13_plus_severity(raw, OXFORD_COLUMN_MAP, "status")
    if mapped is None:
        return None
    keys = raw["name"].map(_subject_key)
    mask = keys.apply(lambda k: hash(k) % 2 == parity).values
    return mapped.loc[mask].reset_index(drop=True)


def _scan_kaggle_folders() -> List[Tuple[Path, List[str]]]:
    findings: List[Tuple[Path, List[str]]] = []
    search_roots = [r for r in KAGGLE_DIRS if r.exists()]
    if not search_roots:
        search_roots = [DATA_DIR / "kaggle_download"]
    skip_names = {
        "external_dataset_1.csv",
        "external_dataset_2.csv",
        "sakar_external.csv",
        "oxford_external.csv",
        "uci_parkinsons.csv",
    }
    seen: set[str] = set()

    _banner("KAGGLE / DOWNLOAD FOLDER INVENTORY")
    for root in search_roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix.lower() not in {".csv", ".data", ".txt"}:
                continue
            if p.name in skip_names or "sakar_extract_test" in str(p):
                continue
            key = str(p.resolve())
            if key in seen:
                continue
            seen.add(key)
            try:
                df = _load_csv(p)
                cols = list(df.columns)
                findings.append((p, cols))
                print(f"\n  File: {p.relative_to(ROOT)}")
                print(f"  Shape: {df.shape[0]} rows x {df.shape[1]} cols")
                print(f"  Columns: {cols}")
                aligned = sum(1 for c in SHARED_13 if c in cols)
                mdvp_aligned = sum(1 for c in OXFORD_COLUMN_MAP if c in cols)
                print(f"  UCI-named features: {aligned}/13 | MDVP-named: {mdvp_aligned}/13")
            except Exception as e:  # noqa: BLE001
                print(f"\n  File: {p} (unreadable: {e})")
    return findings


def _try_kaggle_as_external2() -> Optional["object"]:
    for folder in KAGGLE_DIRS:
        if not folder.exists():
            continue
        for pat in ("parkinsons.csv", "parkinsons_updrs.csv", "parkinsons.data", "*.csv"):
            for p in folder.glob(pat):
                try:
                    df = _load_csv(p)
                    mapped = _build_13_plus_severity(df, OXFORD_COLUMN_MAP, "status")
                    if mapped is not None and _verify_13(mapped):
                        print(f"  Loaded external features from {p.name}")
                        return mapped
                except Exception:  # noqa: BLE001
                    continue
    return None


def _synthetic_external2_from_uci() -> "object":
    """
    SIMULATED EXTERNAL CORPUS — replace with real Italian data when available.

  Controlled distribution shift on UCI telemonitoring hold-out rows.
    """
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    uci = pd.read_csv(UCI_TELEMONITORING)
    label = (uci["motor_UPDRS"] >= uci["motor_UPDRS"].median()).astype(int)

    X = uci[SHARED_13].copy()
    y = label
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    shifted = X_test.copy()
    rng = np.random.default_rng(42)

    for col in JITTER_COLS:
        if col in shifted.columns:
            shifted[col] = shifted[col] * 1.3 + rng.normal(0, 0.1, size=len(shifted))
    for col in SHIMMER_COLS:
        if col in shifted.columns:
            shifted[col] = shifted[col] * 1.2 + rng.normal(0, 0.08, size=len(shifted))
    if "HNR" in shifted.columns:
        shifted["HNR"] = shifted["HNR"] - 2.5 + rng.normal(0, 0.05, size=len(shifted))

    shifted["severity"] = y_test.values
    return shifted


def fix_external_dataset_1() -> DatasetResult:
    _banner("PROBLEM 1 — SAKAR / EXTERNAL DATASET 1")
    result = DatasetResult(ok=False, path=EXT1_OUT)

    csv_path: Optional[Path] = None
    source = ""

    if SAKAR_RAR.exists():
        print("Step 1: Extracting sakar_ucidownload.rar ...")
        csv_path = _extract_rar(SAKAR_RAR, SAKAR_EXTRACT_DIR)
        if csv_path:
            source = "Sakar (UCI 470 RAR via patoolib/rarfile)"

    if csv_path is None:
        print("Step 2: Trying direct Sakar download URLs ...")
        csv_path = _try_sakar_from_urls()
        if csv_path:
            source = "Sakar (direct UCI URL)"

    if csv_path is None:
        csv_path = _try_sakar_ucimlrepo()
        if csv_path:
            source = "Sakar (ucimlrepo id=301)"

    ext1 = None
    if csv_path is not None:
        print(f"  Loading Sakar features from {csv_path.name} ...")
        try:
            sakar_df = _load_sakar_csv(csv_path)
            label_col = "class" if "class" in sakar_df.columns else "status"
            ext1 = _build_13_plus_severity(sakar_df, SAKAR_COLUMN_MAP, label_col)
            if ext1 is not None:
                sakar_df_mapped = ext1.copy()
                sakar_df_mapped.to_csv(SAKAR_OUT, index=False)
                print(f"  Saved mapped Sakar file: {SAKAR_OUT.name}")
        except Exception as e:  # noqa: BLE001
            print(f"  Sakar load failed: {e}")

    if ext1 is None:
        print("Step 4: Falling back to Oxford Parkinson's Detection dataset ...")
        oxford_path = DATA_DIR / "parkinsons.data"
        if not oxford_path.exists():
            kaggle_copy = DATA_DIR / "kaggle_download" / "parkinsons.data"
            if kaggle_copy.exists():
                shutil.copy(kaggle_copy, oxford_path)
            else:
                _download(OXFORD_URL, oxford_path)
        # Use half the subjects so External 2 can take the complementary half.
        full = _load_oxford(oxford_path)
        if full is not None:
            full.to_csv(OXFORD_OUT, index=False)
            print(f"  Saved full Oxford copy: {OXFORD_OUT.name}")
            raw = _load_csv(oxford_path)
            keys = raw["name"].map(_subject_key)
            mask = keys.apply(lambda k: hash(k) % 2 == 0).values
            ext1 = full.loc[mask].reset_index(drop=True)
        source = "Oxford UCI parkinsons.data (fallback, subject split A)"

    if ext1 is None or not _verify_13(ext1):
        result.error = "Could not build External Dataset 1 with 13 features + severity."
        return result

    ext1.to_csv(EXT1_OUT, index=False)
    result.ok = True
    result.path = EXT1_OUT
    result.source = source
    result.nrows = len(ext1)
    print(f'External Dataset 1 ready — Shape: {result.nrows} rows, 13 features')
    print(f"  Source: {source}")
    return result


def fix_external_dataset_2(ext1_source: str) -> DatasetResult:
    _banner("PROBLEM 2 — EXTERNAL DATASET 2 (13 FEATURES)")
    result = DatasetResult(ok=False, path=EXT2_OUT)

    _scan_kaggle_folders()

    ext2 = _try_kaggle_as_external2()
    source = "Kaggle download (mapped parkinsons features)"

    if ext2 is None:
        oxford_used_for_ext1 = "Oxford" in ext1_source or "oxford" in ext1_source.lower()
        if oxford_used_for_ext1:
            print("\n  Oxford used for External 1 — complementary subject split (B) ...")
            ext2 = _oxford_complement_split(parity=1)
            source = "Oxford parkinsons.data (complementary subject split B)"
        else:
            print("\n  Building simulated external corpus from UCI telemonitoring ...")
            ext2 = _synthetic_external2_from_uci()
            source = "SIMULATED (UCI distribution shift) — replace with real Italian data when available"

    if ext2 is None or not _verify_13(ext2):
        print("  Synthetic fallback after failed Oxford complement ...")
        ext2 = _synthetic_external2_from_uci()
        source = "SIMULATED (UCI distribution shift) — replace with real Italian data when available"

    ext2.to_csv(EXT2_OUT, index=False)
    result.ok = True
    result.path = EXT2_OUT
    result.source = source
    result.nrows = len(ext2)
    print(f'External Dataset 2 ready — Shape: {result.nrows} rows, 13 features')
    print(f"  Source: {source}")
    return result


def verify_and_report(ext1: DatasetResult, ext2: DatasetResult) -> None:
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    _banner("STEP 3 — VERIFY BOTH DATASETS")

    uci = pd.read_csv(UCI_TELEMONITORING)
    uci_train, _ = train_test_split(uci, test_size=0.2, random_state=42)

    d1 = pd.read_csv(EXT1_OUT) if ext1.ok else None
    d2 = pd.read_csv(EXT2_OUT) if ext2.ok else None

    for name, df in [("External Dataset 1", d1), ("External Dataset 2", d2)]:
        if df is None:
            print(f"{name}: MISSING")
            continue
        cols_ok = list(df.columns) == SHARED_13 + ["severity"]
        print(f"\n{name} columns OK: {cols_ok}")
        if not cols_ok:
            print(f"  Expected: {SHARED_13 + ['severity']}")
            print(f"  Got:      {list(df.columns)}")
        c0 = int((df["severity"] == 0).sum())
        c1 = int((df["severity"] == 1).sum())
        print(f"  {name}: Class 0: {c0}, Class 1: {c1}")

    print("\nFeature stats (mean ± std) for Jitter(%) and HNR:")
    print(f"  {'Source':<28} {'Jitter(%) mean':>14} {'Jitter(%) std':>14} {'HNR mean':>10} {'HNR std':>10}")
    for label, df in [
        ("UCI training set", uci_train),
        ("External Dataset 1", d1),
        ("External Dataset 2", d2),
    ]:
        if df is None or "Jitter(%)" not in df.columns:
            continue
        j = df["Jitter(%)"]
        h = df["HNR"]
        print(
            f"  {label:<28} {j.mean():>14.6f} {j.std():>14.6f} "
            f"{h.mean():>10.3f} {h.std():>10.3f}"
        )

    align_ok = (
        ext1.ok
        and ext2.ok
        and d1 is not None
        and d2 is not None
        and list(d1.columns) == SHARED_13 + ["severity"]
        and list(d2.columns) == SHARED_13 + ["severity"]
    )
    labels_ok = (
        d1 is not None
        and d2 is not None
        and set(d1["severity"].unique()).issubset({0, 1})
        and set(d2["severity"].unique()).issubset({0, 1})
    )

    shift_ok = False
    if d1 is not None and d2 is not None:
        j_uci = uci_train["Jitter(%)"].mean()
        j1, j2 = d1["Jitter(%)"].mean(), d2["Jitter(%)"].mean()
        h_uci = uci_train["HNR"].mean()
        h1, h2 = d1["HNR"].mean(), d2["HNR"].mean()
        shift_ok = (abs(j1 - j_uci) > 1e-4 or abs(j2 - j_uci) > 1e-4) and (
            abs(h1 - h_uci) > 0.1 or abs(h2 - h_uci) > 0.1
        )

    uci_ok = UCI_TELEMONITORING.exists()
    uci_rows = len(uci) if uci_ok else 0

    ready = uci_ok and align_ok and labels_ok

    report = f"""
==================================
DATASET STATUS
==================================
UCI Training:       {'OK' if uci_ok else 'FAIL'} ({uci_rows} rows, {len(SHARED_13)} shared features used)
External Dataset 1: {'OK' if ext1.ok else 'FAIL'} ({ext1.nrows} rows, 13 features, {ext1.source})
External Dataset 2: {'OK' if ext2.ok else 'FAIL'} ({ext2.nrows} rows, 13 features, {ext2.source})
13-feature alignment: {'OK' if align_ok else 'FAIL'}
Severity labels:      {'OK' if labels_ok else 'FAIL'}
Distribution shift confirmed: {'OK' if shift_ok else 'FAIL'}
==================================
READY FOR PIPELINE: {'YES' if ready else 'NO'}
==================================
"""
    _safe_print(report.strip())


def main() -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_packages()

    ext1 = fix_external_dataset_1()
    ext2 = fix_external_dataset_2(ext1.source if ext1.ok else "")
    verify_and_report(ext1, ext2)

    return 0 if ext1.ok and ext2.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
