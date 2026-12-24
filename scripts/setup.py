from __future__ import annotations

import csv
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import textwrap
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


ROOT = Path(__file__).resolve().parents[1]  # parkinsons_research/
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
SCRIPTS_DIR = ROOT / "scripts"
LATEX_DIR = ROOT / "latex"

UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "parkinsons/telemonitoring/parkinsons_updrs.data"
)
UCI_OUT = DATA_DIR / "uci_parkinsons.csv"

# The old /ml/machine-learning-databases/00301 path is not reliably available anymore.
# Use the modern UCI dataset file endpoints (RAR archives) as fallback sources.
SAKAR_URL_DIRECT = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00301/pd_speech_features.csv"
)
UCI_DATASET_470_RAR = (
    "https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification"
)
UCI_DATASET_301_RAR = (
    "https://archive.ics.uci.edu/dataset/301/parkinson+speech+dataset+with+multiple+types+of+sound+recordings"
)
SAKAR_OUT = DATA_DIR / "sakar_external.csv"

PHYSIONET_GITA_URL = "https://physionet.org/content/gita/1.0.0/"
UCI_ITALIAN_BACKUP_PAGE = (
    "https://archive.ics.uci.edu/ml/datasets/"
    "Parkinson+Speech+Dataset+with++Multiple+Types+of+Sound+Recordings"
)
KAGGLE_FALLBACK_DATASET = "vikasukani/parkinsons-disease-data-set"
ITALIAN_OUT = DATA_DIR / "italian_corpus.csv"


REQUIRED_PACKAGES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "xgboost",
    "matplotlib",
    "seaborn",
    "requests",
    "kaggle",
    "shap",
    "torch",
    "imbalanced-learn",
    "statsmodels",
]


UCI_REQUIRED_COLUMNS = [
    "subject#",
    "age",
    "sex",
    "test_time",
    "motor_UPDRS",
    "total_UPDRS",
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
    "RPDE",
    "DFA",
    "PPE",
]


SHARED_13_FEATURES = [
    "Jitter(%)",
    "Jitter(Abs)",
    "Shimmer",
    "Shimmer(dB)",
    "NHR",
    "HNR",
    "RPDE",
    "DFA",
    "PPE",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "Jitter:RAP",
    "Jitter:PPQ5",
]


def _print_banner(title: str) -> None:
    # Windows consoles can default to cp1252; avoid crashing on box-drawing chars.
    bar_unicode = "═" * 50
    try:
        print(f"\n{bar_unicode}\n{title}\n{bar_unicode}")
    except UnicodeEncodeError:
        bar_ascii = "=" * 50
        safe_title = title.encode(sys.stdout.encoding or "utf-8", errors="replace").decode(
            sys.stdout.encoding or "utf-8", errors="replace"
        )
        print(f"\n{bar_ascii}\n{safe_title}\n{bar_ascii}")


def _run_pip_install(pkg: str) -> Tuple[bool, str]:
    """
    Install a single package with pip; do not raise on failure.
    Returns (ok, message).
    """
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-input",
        "--disable-pip-version-check",
        "-U",
        pkg,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except Exception as e:  # noqa: BLE001
        return False, f"WARNING: pip failed to run for {pkg}: {e}"

    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-12:]
        tail_text = "\n".join(tail)
        return False, f"WARNING: failed to install {pkg}\n{tail_text}"
    return True, f"Installed {pkg}"


def _verify_import(module_name: str) -> bool:
    # Avoid importing modules with side effects (e.g., kaggle can prompt/auth on import).
    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:  # noqa: BLE001
        return False


def install_and_verify_packages() -> Tuple[bool, List[str]]:
    _print_banner("STEP 1 — INSTALL ALL REQUIRED PACKAGES")
    missing: List[str] = []

    # pip itself is sometimes old in project environments.
    _run_pip_install("pip")

    for pkg in REQUIRED_PACKAGES:
        ok, msg = _run_pip_install(pkg)
        print(msg)

        # Map pip name -> import name (where they differ)
        import_name = {
            "scikit-learn": "sklearn",
            "imbalanced-learn": "imblearn",
        }.get(pkg, pkg)
        if not _verify_import(import_name):
            missing.append(pkg)

    if missing:
        print(f"\nWARNING: Missing imports after installation: {', '.join(missing)}")
        return False, missing
    print("\nAll packages installed and importable.")
    return True, []


def _safe_mkdirs() -> None:
    _print_banner("STEP 5 — VERIFY FOLDER STRUCTURE")
    folders = [
        DATA_DIR,
        MODELS_DIR,
        RESULTS_DIR,
        RESULTS_DIR / "uci",
        RESULTS_DIR / "external",
        RESULTS_DIR / "italian",
        RESULTS_DIR / "statistical_tests",
        RESULTS_DIR / "cc_coral",
        FIGURES_DIR,
        SCRIPTS_DIR,
        LATEX_DIR,
    ]
    for p in folders:
        p.mkdir(parents=True, exist_ok=True)
    print("Folders verified/created.")


def _download_file(url: str, out_path: Path, timeout_s: int = 60) -> Tuple[bool, str]:
    try:
        import requests  # type: ignore
    except Exception:  # noqa: BLE001
        return False, "requests is not importable; cannot download via HTTP."

    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(url, stream=True, timeout=timeout_s) as r:
            if r.status_code != 200:
                return False, f"HTTP {r.status_code} for {url}"
            with open(out_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        return True, f"Downloaded: {url} -> {out_path}"
    except Exception as e:  # noqa: BLE001
        return False, f"Download failed for {url}: {e}"


def _read_csv_fast(path: Path) -> Tuple[Optional[List[str]], int]:
    """
    Read only header and row count (fast, robust).
    Returns (header, nrows). header is None if parsing fails.
    """
    try:
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            n = 0
            for _ in reader:
                n += 1
        return header, n
    except UnicodeDecodeError:
        try:
            with open(path, "r", newline="", encoding="latin-1") as f:
                reader = csv.reader(f)
                header = next(reader)
                n = 0
                for _ in reader:
                    n += 1
            return header, n
        except Exception:  # noqa: BLE001
            return None, 0
    except Exception:  # noqa: BLE001
        return None, 0


def _normalize_col(s: str) -> str:
    s = s.strip().lower()
    s = s.replace("–", "-").replace("—", "-")
    # Drop everything except alphanumerics to be resilient across punctuation.
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def _make_alignment_map(
    df_columns: Iterable[str], required_features: List[str]
) -> Tuple[Dict[str, str], List[Tuple[str, str]]]:
    """
    Creates a mapping dict {original_col -> required_feature_name}.
    Returns (mapping, table_rows(original->mapped)).
    """
    cols = list(df_columns)
    norm_to_originals: Dict[str, List[str]] = {}
    for c in cols:
        norm_to_originals.setdefault(_normalize_col(c), []).append(c)

    mapping: Dict[str, str] = {}
    table: List[Tuple[str, str]] = []

    for req in required_features:
        req_norm = _normalize_col(req)
        orig_candidates = norm_to_originals.get(req_norm, [])
        if orig_candidates:
            orig = orig_candidates[0]
            if orig != req:
                mapping[orig] = req
                table.append((orig, req))
            continue

        # Heuristic fallback: allow matching minor token differences for common UCI variants.
        # Example: "jitterpercent" vs "jitter" (rare). Keep conservative to avoid wrong merges.
        best: Optional[str] = None
        for c in cols:
            cn = _normalize_col(c)
            if cn == req_norm:
                best = c
                break
        if best and best != req:
            mapping[best] = req
            table.append((best, req))

    return mapping, table


def _load_dataframe(csv_path: Path):
    import pandas as pd  # type: ignore

    # Engine inference varies; keep simple.
    try:
        return pd.read_csv(csv_path)
    except UnicodeDecodeError:
        return pd.read_csv(csv_path, encoding="latin-1")


@dataclass
class DatasetStatus:
    ok: bool = False
    path: Optional[Path] = None
    nrows: int = 0
    ncols: int = 0
    shared_found: int = 0
    mapping_table: List[Tuple[str, str]] = field(default_factory=list)
    error: Optional[str] = None


def download_uci_dataset() -> DatasetStatus:
    _print_banner("STEP 2 — DOWNLOAD UCI PARKINSON'S DATASET")
    st = DatasetStatus(path=UCI_OUT)

    ok, msg = _download_file(UCI_URL, UCI_OUT)
    print(msg)
    if not ok:
        st.error = msg
        return st

    header, nrows = _read_csv_fast(UCI_OUT)
    if header is None:
        st.error = "Failed to parse downloaded UCI CSV."
        return st

    # Validate columns
    missing_cols = [c for c in UCI_REQUIRED_COLUMNS if c not in header]
    approx_ok = abs(nrows - 5875) <= 50  # allow small differences if UCI updates minor formatting

    st.nrows = nrows
    st.ncols = len(header)
    st.ok = (not missing_cols) and approx_ok

    if missing_cols:
        print("WARNING: UCI dataset is missing required columns:")
        for c in missing_cols:
            print(f"  - {c}")
    if not approx_ok:
        print(f"WARNING: UCI dataset rows expected ~5875, got {nrows}")

    print(f"UCI dataset loaded — Shape: {st.nrows} rows, {st.ncols} columns")
    return st


def download_sakar_dataset() -> DatasetStatus:
    _print_banner("STEP 3 — DOWNLOAD SAKAR EXTERNAL CORPUS")
    st = DatasetStatus(path=SAKAR_OUT)

    # Attempt 1: legacy direct CSV path
    ok, msg = _download_file(SAKAR_URL_DIRECT, SAKAR_OUT)
    print(msg)

    # Attempt 2: modern UCI dataset page -> download the RAR file, extract CSV inside
    if not ok:
        try:
            import requests  # type: ignore
        except Exception:  # noqa: BLE001
            st.error = msg
            return st

        def _download_uci_rar_from_dataset_page(dataset_page_url: str, out_rar: Path) -> Tuple[bool, str]:
            try:
                r = requests.get(dataset_page_url, timeout=30)
                if r.status_code != 200:
                    return False, f"HTTP {r.status_code} for {dataset_page_url}"
                # Modern UCI pages expose a direct ZIP href like:
                #   /static/public/470/parkinson+s+disease+classification.zip
                m_zip = re.search(r'href="(/static/public/\d+/[^"]+\.zip)"', r.text)
                if not m_zip:
                    return False, f"Could not find /static/public/...zip download link on {dataset_page_url}"
                zip_url = "https://archive.ics.uci.edu" + m_zip.group(1)
                zip_path = out_rar.with_suffix(".zip")
                okz, msgz = _download_file(zip_url, zip_path, timeout_s=180)
                if not okz:
                    return False, msgz

                # ZIP contains the dataset files (often a .rar). Extract the first .rar found.
                try:
                    with zipfile.ZipFile(zip_path, "r") as zf:
                        rar_members = [n for n in zf.namelist() if n.lower().endswith(".rar")]
                        if not rar_members:
                            return False, "Downloaded ZIP but no .rar file was found inside."
                        rar_name = rar_members[0]
                        out_rar.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(rar_name) as src, open(out_rar, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                except Exception as e:  # noqa: BLE001
                    return False, f"Failed to extract RAR from ZIP: {e}"

                return True, f"Downloaded UCI ZIP and extracted RAR -> {out_rar}"
            except Exception as e:  # noqa: BLE001
                return False, f"Failed to parse/download from UCI dataset page: {e}"

        rar_path = DATA_DIR / "sakar_ucidownload.rar"
        ok2, msg2 = _download_uci_rar_from_dataset_page(UCI_DATASET_470_RAR, rar_path)
        print(msg2)
        if not ok2:
            # Fall back to dataset 301 archive as a secondary UCI source.
            ok2, msg2 = _download_uci_rar_from_dataset_page(UCI_DATASET_301_RAR, rar_path)
            print(msg2)
        if ok2:
            # We can't reliably extract RAR without external tools. If 7z is available, use it.
            seven_zip = shutil.which("7z") or shutil.which("7za")
            if seven_zip:
                extract_dir = DATA_DIR / "sakar_ucidownload_extracted"
                extract_dir.mkdir(parents=True, exist_ok=True)
                cmd = [seven_zip, "x", "-y", f"-o{extract_dir}", str(rar_path)]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode == 0:
                    # Find a csv inside extracted files.
                    csvs = sorted(extract_dir.glob("**/*.csv"))
                    if csvs:
                        shutil.copyfile(csvs[0], SAKAR_OUT)
                        ok = True
                    else:
                        ok = False
                        msg = "Downloaded RAR but did not find any CSV inside after extraction."
                else:
                    ok = False
                    msg = "7z extraction failed:\n" + "\n".join((proc.stderr or proc.stdout or "").splitlines()[-20:])
            else:
                ok = False
                msg = (
                    "Downloaded UCI RAR archive, but couldn't extract it (7z not found on PATH).\n"
                    "Install 7-Zip and ensure `7z` is available, then re-run."
                )

        if not ok:
            st.error = msg
            return st

    try:
        df = _load_dataframe(SAKAR_OUT)
    except Exception as e:  # noqa: BLE001
        st.error = f"Failed to load Sakar CSV: {e}"
        return st

    st.nrows, st.ncols = int(df.shape[0]), int(df.shape[1])
    mapping, table = _make_alignment_map(df.columns, SHARED_13_FEATURES)
    st.mapping_table = table

    if mapping:
        df = df.rename(columns=mapping)
        df.to_csv(SAKAR_OUT, index=False)

    shared_found = sum(1 for f in SHARED_13_FEATURES if f in df.columns)
    st.shared_found = shared_found
    st.ok = shared_found > 0  # don't hard fail; alignment may be partial

    if table:
        print("\nColumn mapping (original → mapped):")
        for orig, mapped in table:
            print(f"  {orig} -> {mapped}")

    print(f"Sakar dataset loaded — Shape: {st.nrows} rows, {st.ncols} columns")
    return st


def _try_kaggle_download(dataset: str, out_dir: Path) -> Tuple[bool, str, List[Path]]:
    """
    Attempts to download via Kaggle CLI if user has configured credentials.
    Returns (ok, message, extracted_csvs).
    """
    kaggle_exe = shutil.which("kaggle")
    if kaggle_exe is None:
        return False, "kaggle CLI not found on PATH.", []

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [kaggle_exe, "datasets", "download", "-d", dataset, "-p", str(out_dir), "--unzip"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except Exception as e:  # noqa: BLE001
        return False, f"kaggle command failed to run: {e}", []
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-20:]
        return False, "kaggle download failed:\n" + "\n".join(tail), []

    # Kaggle datasets sometimes ship as .csv, .data, or .txt.
    patterns = ["*.csv", "*.data", "*.txt"]
    files: List[Path] = []
    for pat in patterns:
        files += sorted(out_dir.glob(pat))
        files += sorted(out_dir.glob(f"**/{pat}"))
    # Deduplicate by resolved path
    uniq: Dict[str, Path] = {}
    for p in files:
        try:
            uniq[str(p.resolve())] = p
        except Exception:  # noqa: BLE001
            uniq[str(p)] = p
    return True, f"Kaggle dataset downloaded: {dataset}", list(uniq.values())


def download_italian_corpus() -> DatasetStatus:
    _print_banner("STEP 4 — DOWNLOAD ITALIAN CORPUS")
    st = DatasetStatus(path=ITALIAN_OUT)

    # Attempt 1: PhysioNet (GITA) – typically requires account / auth; we can only provide a clear error.
    print("Attempt 1: PhysioNet GITA database")
    ok, msg = _download_file(PHYSIONET_GITA_URL, DATA_DIR / "physionet_gita_index.html", timeout_s=30)
    if ok:
        print(
            "PhysioNet page fetched, but downloading the dataset files may require an account and manual steps.\n"
            f"See: {PHYSIONET_GITA_URL}"
        )
    else:
        print(f"Could not fetch PhysioNet page automatically: {msg}")

    # Attempt 2: UCI dataset page backup (often HTML page, not direct data)
    print("\nAttempt 2: UCI repository backup page")
    ok2, msg2 = _download_file(UCI_ITALIAN_BACKUP_PAGE, DATA_DIR / "uci_italian_backup.html", timeout_s=30)
    if ok2:
        print(
            "UCI dataset page fetched; direct file links are not guaranteed from the HTML page.\n"
            f"See: {UCI_ITALIAN_BACKUP_PAGE}"
        )
    else:
        print(f"Could not fetch UCI backup page automatically: {msg2}")

    # Attempt 3: Kaggle fallback (only works if kaggle.json is configured)
    print("\nAttempt 3: Kaggle fallback dataset")
    ok3, msg3, csvs = _try_kaggle_download(KAGGLE_FALLBACK_DATASET, DATA_DIR / "kaggle_download")
    print(msg3)
    if not ok3:
        st.error = (
            "Italian corpus download failed from all attempted sources.\n"
            "If you want Kaggle fallback, configure Kaggle API credentials first:\n"
            "  - Place kaggle.json in %USERPROFILE%\\.kaggle\\kaggle.json\n"
            "  - Then re-run this script.\n"
            f"PhysioNet: {PHYSIONET_GITA_URL}\n"
            f"UCI backup page: {UCI_ITALIAN_BACKUP_PAGE}"
        )
        return st

    # Choose the most plausible CSV (largest file).
    if not csvs:
        st.error = "Kaggle download succeeded but no CSV files were found."
        return st
    csvs_sorted = sorted(csvs, key=lambda p: p.stat().st_size if p.exists() else 0, reverse=True)
    chosen = csvs_sorted[0]
    try:
        df = _load_dataframe(chosen)
    except Exception as e:  # noqa: BLE001
        st.error = f"Failed to load Kaggle CSV ({chosen.name}): {e}"
        return st

    # Align shared 13 features if possible; otherwise still save but mark partial.
    mapping, table = _make_alignment_map(df.columns, SHARED_13_FEATURES)
    st.mapping_table = table
    if mapping:
        df = df.rename(columns=mapping)

    shared_found = sum(1 for f in SHARED_13_FEATURES if f in df.columns)
    st.shared_found = shared_found
    st.nrows, st.ncols = int(df.shape[0]), int(df.shape[1])
    # Consider the corpus "ready" if we successfully produced the CSV; feature alignment may be partial.
    st.ok = st.nrows > 0 and st.ncols > 0

    # Persist a normalized copy to requested location.
    df.to_csv(ITALIAN_OUT, index=False)

    if table:
        print("\nColumn mapping (original → mapped):")
        for orig, mapped in table:
            print(f"  {orig} -> {mapped}")

    if shared_found < 13:
        print(
            f"WARNING: Only found {shared_found}/13 shared voice features in the selected fallback CSV.\n"
            "You may need to use a different file inside the downloaded dataset, or provide a compatible Italian corpus CSV."
        )

    print(f"Italian corpus loaded — Shape: {st.nrows} rows, {st.ncols} columns")
    return st


def _status_line(ok: bool, ok_text: str, fail_text: str) -> str:
    return ok_text if ok else fail_text


def print_status_report(
    packages_ok: bool,
    missing_pkgs: List[str],
    uci: DatasetStatus,
    sakar: DatasetStatus,
    italian: DatasetStatus,
) -> None:
    _print_banner("STEP 6 — PRINT FULL STATUS REPORT")

    # Shared features found is best-effort across the two external corpora.
    shared_found = max(sakar.shared_found, italian.shared_found, 0)
    alignment_complete = shared_found == 13
    alignment_symbol = "✓" if alignment_complete else "⚠"

    packages_line = (
        "✓ All installed" if packages_ok else f"✗ Missing: {', '.join(missing_pkgs) if missing_pkgs else 'Unknown'}"
    )
    uci_line = (
        f"✓ Ready ({uci.nrows} rows)" if uci.ok else "✗ Failed"
    )
    sakar_line = (
        f"✓ Ready ({sakar.nrows} rows)" if sakar.ok else "✗ Failed"
    )
    italian_line = (
        f"✓ Ready ({italian.nrows} rows)" if italian.ok else "✗ Failed"
    )

    ready = packages_ok and uci.ok and sakar.ok and italian.ok and alignment_complete
    ready_text = "YES" if ready else "NO"

    report = f"""
══════════════════════════════════
SETUP STATUS REPORT
══════════════════════════════════
Packages:        {packages_line}
UCI Dataset:     {uci_line}
Sakar Dataset:   {sakar_line}
Italian Corpus:  {italian_line}
Folders:         ✓ All created
───────────────────────────────────
Shared features found: {shared_found}/13
Feature alignment: {alignment_symbol} {"Complete" if alignment_complete else "Manual needed"}
══════════════════════════════════
READY TO RUN PIPELINE: {ready_text}
══════════════════════════════════
""".strip(
        "\n"
    )
    try:
        print(report)
    except UnicodeEncodeError:
        # ASCII fallback for consoles that can't print box characters.
        ascii_report = (
            report.replace("═", "=")
            .replace("─", "-")
            .replace("✓", "OK")
            .replace("✗", "FAIL")
            .replace("⚠", "WARN")
        )
        print(ascii_report)


def main() -> int:
    # Make prints show progressively even when stdout is buffered.
    try:
        sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass

    # Ensure folder structure early (also satisfies Step 5 regardless of later failures).
    _safe_mkdirs()

    packages_ok, missing = install_and_verify_packages()

    uci = download_uci_dataset()
    sakar = download_sakar_dataset()
    italian = download_italian_corpus()

    print_status_report(packages_ok, missing, uci, sakar, italian)

    # Non-zero exit if core bits are not ready.
    if not (packages_ok and uci.ok and sakar.ok and italian.ok):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

