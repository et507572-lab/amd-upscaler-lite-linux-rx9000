import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if getattr(sys, "frozen", False):
    APP_DIR = os.path.dirname(sys.executable)
else:
    APP_DIR = os.path.dirname(os.path.abspath(__file__))


def _apply_env():
    """Env vars that must be set BEFORE torch/MIOpen is imported.

    All three are opt-in (default off) and need an app restart to take effect.
    """
    try:
        import json
        with open(os.path.join(APP_DIR, "settings.json"), encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return
    if d.get("safe_mode_no_cache"):
        os.environ["MIOPEN_DISABLE_CACHE"] = "1"
        print("[safe-mode] MIOpen cache disabled for this run")
    if d.get("alloc_expandable"):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        print("[alloc] expandable_segments enabled (UNTESTED on ROCm)")
    if d.get("winograd_find", True):
        os.environ["MIOPEN_FIND_MODE"] = "NORMAL"
        print("[winograd] MIOPEN_FIND_MODE=NORMAL (full find incl. Winograd kernels)")
    if "MIGRAPHX_ENABLE_WINOGRAD" not in os.environ:
        os.environ["MIGRAPHX_ENABLE_WINOGRAD"] = "1" if d.get("migx_winograd", False) else "0"
        print(f"[migx] MIGRAPHX_ENABLE_WINOGRAD={os.environ['MIGRAPHX_ENABLE_WINOGRAD']}")


def main():
    _apply_env()
    selftest = "--selftest-ui" in sys.argv
    if selftest:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    if "--selftest-e2e" in sys.argv:
        args = sys.argv[sys.argv.index("--selftest-e2e") + 1:]
        resume = "--resume" in args
        args = [a for a in args if a != "--resume"]
        from rve_lite import pipeline
        from rve_lite.settings import Settings
        s = Settings(os.path.join(APP_DIR, "settings.json"))
        if resume:
            import glob
            cands = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(args[0])),
                                                  "RVELite_jobs", "*")), key=os.path.getmtime)
            if not cands:
                print("no job to resume")
                return 1
            jd = cands[-1]
            print("resume:", jd)
            man = pipeline.load(jd)
            out = pipeline.run(man, man.get("settings", s.data), on_log=print)
        else:
            man = pipeline.prepare(args[0], s)
            out = pipeline.run(man, s, on_log=print)
        print("OUT:", out)
        return 0
    from rve_lite.ui_main import run
    return run(selftest)


if __name__ == "__main__":
    sys.exit(main())
