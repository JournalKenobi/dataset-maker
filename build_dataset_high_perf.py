import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightkurve as lk
import logging
import os
import shutil
import multiprocessing

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from astropy.timeseries import BoxLeastSquares

# =========================================================
# CONFIG - TUNED FOR 6 CORES / 12 THREADS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "dataset_output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(OUTPUT_DIR / "optimized_build.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# HARDWARE TUNING
# We use more workers than cores because many are waiting on network I/O (downloads)
TOTAL_CORES = multiprocessing.cpu_count()
MAX_MATH_WORKERS = max(1, TOTAL_CORES - 1) # Keep 1 for OS/Logging
MAX_DOWNLOAD_THREADS = TOTAL_CORES * 2     # Threads are light, good for I/O

WINDOW_SIZE = 512
MIN_POINTS = 1000
MAX_SAMPLES_PER_CLASS = 1500
PHASE_MIN = -0.03
PHASE_MAX = 0.03

# INPUT FILES
CONFIRMED_PLANETS = "final_confirmed_planets.csv"
TOI_FALSE_POSITIVES = "final_toi_false_positives.csv"
ECLIPSING_BINARIES = "final_eclipsing_binaries.csv"
RANDOM_STARS = "final_random_noisy_stars.csv"

# CHECKPOINT FILES
CHECKPOINT_FILE = OUTPUT_DIR / "dataset_checkpoint.csv"
MANIFEST_FILE = OUTPUT_DIR / "manifest_checkpoint.csv"

# =========================================================
# UTILITIES
# =========================================================

def clear_cache():
    cache_dir = Path("/home/journalkenobi/.lightkurve/cache")
    if cache_dir.exists():
        try:
            shutil.rmtree(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            logger.warning(f"Failed to clear cache: {e}")

def normalize_flux(flux):
    flux = np.asarray(flux, dtype=np.float32)
    mean, std = np.mean(flux), np.std(flux)
    if std <= 1e-8: return None
    return ((flux - mean) / std).astype(np.float32)

def resize_vector(values, size=512):
    return np.interp(np.linspace(0, 1, size), np.linspace(0, 1, len(values)), values)

def run_bls(time, flux):
    periods = np.exp(np.linspace(np.log(0.5), np.log(30), 5000))
    durations = np.linspace(0.05, 0.3, 20)
    bls = BoxLeastSquares(time, flux)
    result = bls.power(periods, durations)
    idx = np.argmax(result.power)
    return {
        "period": float(result.period[idx]),
        "duration": float(result.duration[idx]),
        "t0": float(result.transit_time[idx]),
        "power": float(result.power[idx])
    }

# =========================================================
# CORE PROCESSING LOGIC
# =========================================================

def analyze_lightcurve(lc, label, tic_id, sector, source_name, true_period, true_t0):
    """CPU-Intensive math performed in a separate process."""
    try:
        lc = lc.select_flux("pdcsap_flux").remove_nans()
        if len(lc) < MIN_POINTS: return None, None
        
        lc = lc.remove_outliers(sigma=5).flatten(window_length=401)
        
        # Check for transit if positive
        if label == 1:
            start, end = np.min(lc.time.value), np.max(lc.time.value)
            n_start = int(np.floor((start - true_t0) / true_period))
            n_end = int(np.ceil((end - true_t0) / true_period))
            found = any(start <= (true_t0 + n * true_period) <= end for n in range(n_start, n_end + 1))
            if not found: return None, None

        time = np.asarray(lc.time.value, dtype=np.float64)
        flux = np.asarray(lc.flux.value, dtype=np.float32)
        
        bls_res = run_bls(time, flux)
        
        # Fold and window
        phase = ((time - bls_res["t0"] + 0.5 * bls_res["period"]) % bls_res["period"]) / bls_res["period"] - 0.5
        mask = (phase >= PHASE_MIN) & (phase <= PHASE_MAX)
        
        if np.sum(mask) < 50: return None, None
        
        p_masked, f_masked = phase[mask], flux[mask]
        order = np.argsort(p_masked)
        fold_flux = resize_vector(f_masked[order], WINDOW_SIZE)
        fold_flux = normalize_flux(fold_flux)
        
        if fold_flux is None: return None, None

        row = {
            "label": label, "tic_id": tic_id, "sector": sector,
            "period": bls_res["period"], "duration": bls_res["duration"],
            "depth": float(np.min(fold_flux)), "bls_power": bls_res["power"]
        }
        for i, v in enumerate(fold_flux): row[f"flux_{i}"] = float(v)
        
        manifest = {"tic_id": tic_id, "sector": sector, "source": source_name}
        return row, manifest
    except Exception:
        return None, None

def download_and_process(target):
    """Thread-safe download that hands off to the process pool for math."""
    tic_id, label, source_name, true_period, true_t0 = target
    results, manifests = [], []
    
    try:
        search = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS")
        if len(search) == 0:
            return [], [{"tic_id": tic_id, "sector": -1, "source": "no_data_found"}]
            
        collection = search.download_all()
        if collection is None:
            return [], [{"tic_id": tic_id, "sector": -1, "source": "download_failed"}]

        # Use ProcessPool for the math parts to bypass GIL
        with ProcessPoolExecutor(max_workers=MAX_MATH_WORKERS) as math_executor:
            math_futures = []
            for lc in collection:
                sector = getattr(lc, "sector", -1)
                math_futures.append(math_executor.submit(
                    analyze_lightcurve, lc, label, tic_id, sector, source_name, true_period, true_t0
                ))
            
            for future in as_completed(math_futures):
                row, man = future.result()
                if row:
                    results.append(row)
                    manifests.append(man)
        
        if not results:
            manifests = [{"tic_id": tic_id, "sector": -1, "source": "filtered_out"}]

    except Exception as e:
        logger.error(f"Error for TIC {tic_id}: {e}")
    
    return results, manifests

# =========================================================
# MAIN EXECUTION
# =========================================================

if __name__ == "__main__":
    # 1. Load data
    def load_and_sample(path, label, source):
        df = pd.read_csv(path)
        sample = df.sample(n=min(MAX_SAMPLES_PER_CLASS, len(df)), random_state=42)
        return [(int(r['tic_id']), label, source, r.get('period', 10.0), r.get('t0', 0.0)) for _, r in sample.iterrows()]

    targets_all = (
        load_and_sample(CONFIRMED_PLANETS, 1, "confirmed") +
        load_and_sample(TOI_FALSE_POSITIVES, 0, "toi_fp") +
        load_and_sample(ECLIPSING_BINARIES, 0, "eb") +
        load_and_sample(RANDOM_STARS, 0, "random")
    )

    # 2. Filter Checkpoints
    processed_tics = set()
    if MANIFEST_FILE.exists():
        try:
            cp_df = pd.read_csv(MANIFEST_FILE)
            processed_tics = set(cp_df['tic_id'].unique())
            logger.info(f"Resuming from checkpoint. {len(processed_tics)} TICs already processed.")
        except Exception: pass

    targets = [t for t in targets_all if t[0] not in processed_tics]
    logger.info(f"Total targets to process: {len(targets)} | System detected: {TOTAL_CORES} cores")

    # 3. High-Concurrency Execution
    # ThreadPool for Downloads (High count) -> ProcessPool inside for Math (Core count)
    with ThreadPoolExecutor(max_workers=MAX_DOWNLOAD_THREADS) as download_executor:
        future_to_tic = {download_executor.submit(download_and_process, t): t[0] for t in targets}
        
        count = 0
        for future in as_completed(future_to_tic):
            tic_id = future_to_tic[future]
            try:
                res_rows, man_rows = future.result()
                
                if res_rows:
                    pd.DataFrame(res_rows).to_csv(CHECKPOINT_FILE, mode='a', header=not CHECKPOINT_FILE.exists(), index=False)
                
                if man_rows:
                    pd.DataFrame(man_rows).to_csv(MANIFEST_FILE, mode='a', header=not MANIFEST_FILE.exists(), index=False)
                
            except Exception as e:
                logger.error(f"Critical failure for TIC {tic_id}: {e}")

            count += 1
            if count % 5 == 0:
                logger.info(f"Progress: {count}/{len(targets)} TICs handled. Total in DB: {len(processed_tics) + count}")
                if count % 20 == 0: clear_cache()

    logger.info("DONE.")
