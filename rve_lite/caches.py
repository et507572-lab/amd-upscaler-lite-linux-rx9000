"""MIOpen / HIP cache handling for RVE-Lite.

Why: MIOpen caches kernel choices + tuning results in ~/.miopen. If the GPU is
overclocked past stability, a run that glitches can cache a bad choice, and the
next run reuses it. These helpers let the UI inspect, clear, and bypass the cache.
"""
import os
import shutil

# MIOPEN_USER_DB_PATH wins if the user set it; otherwise MIOpen uses ~/.miopen
DEFAULT_DIR = os.path.join(os.path.expanduser("~"), ".miopen")


def cache_dir():
    return os.environ.get("MIOPEN_USER_DB_PATH") or DEFAULT_DIR


def cache_info():
    d = cache_dir()
    files, total, newest = 0, 0, 0.0
    for root, _dirs, names in os.walk(d):
        for n in names:
            p = os.path.join(root, n)
            try:
                st = os.stat(p)
            except OSError:
                continue
            files += 1
            total += st.st_size
            newest = max(newest, st.st_mtime)
    return {"path": d, "exists": os.path.isdir(d), "files": files,
            "bytes": total, "newest": newest}


def clear_cache(log=print):
    """Delete the contents of the MIOpen cache dir (never the dir list itself)."""
    d = cache_dir()
    if not os.path.isdir(d):
        log(f"[cache] nothing to clear: {d} not found")
        return 0
    freed = 0
    for name in os.listdir(d):
        p = os.path.join(d, name)
        try:
            if os.path.isdir(p):
                size = sum(os.path.getsize(os.path.join(r, f))
                           for r, _dd, ff in os.walk(p) for f in ff)
                shutil.rmtree(p, ignore_errors=True)
            else:
                size = os.path.getsize(p)
                os.remove(p)
            freed += size
        except OSError as e:  # noqa: BLE001
            log(f"[cache] skip {name}: {e}")
    log(f"[cache] cleared {freed / 1e6:.1f} MB from {d}")
    return freed


def safe_mode_env(enable=True):
    """Env var that stops MIOpen from reading/writing its kernel cache."""
    return {"MIOPEN_DISABLE_CACHE": "1"} if enable else {}
