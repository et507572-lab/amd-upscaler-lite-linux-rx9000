"""Model registry — Linux native (RVE-engine models).

Linux 側無 src.ModelHandler（Windows RVE），registry 直接用 RVE-engine 的模型檔。
Entry format: (name, filename, scale, path).
"""
import os
import re

LINUX_ROOT = os.environ.get("RVE_ENGINE_ROOT") or os.path.expanduser("~/桌面/RVE-engine")

# Linux model entries: (name, filename, scale, path)
_ENTRIES = {
    "interpolate": [
        ("RIFE 4.26-full (Custom, Portable)", "flownet_v4.26.pkl", 2,
         os.path.join(LINUX_ROOT, "drba_compare", "flownet_v4.26.pkl")),
        ("RIFE 4.25-lite (Custom, Portable)", "flownet.pkl", 2,
         os.path.join(LINUX_ROOT, "train_log", "flownet.pkl")),
        ("RIFE 4.15-lite (Custom, Portable)", "RIFEv4.15-lite.pth", 2,
         os.path.join(LINUX_ROOT, "RIFEv4.15-lite.pth")),
    ],
    "denoise": [],
    "decompress": [],
    "upscale": [
        ("AnimeJaNai HD V3.1 Sharp1 Balanced (ONNX)",
         "2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16_nv12.onnx", 2,
         os.path.join(LINUX_ROOT,
                      "2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16_nv12.onnx")),
        ("AnimeJaNai HD V3.1 Sharp1 Performance (ONNX)",
         "2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16_nv12.onnx", 2,
         os.path.join(LINUX_ROOT,
                      "2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16_nv12.onnx")),
        ("AniScale2S", "2x_AniScale2S_Compact_i8_60K(3,第1季).pth", 2,
         os.path.join(LINUX_ROOT, "2x_AniScale2S_Compact_i8_60K(3,第1季).pth")),
        ("Ani4Kv2", "2x_Ani4Kv2_G6i2_Compact(3第2,3季).pth", 2,
         os.path.join(LINUX_ROOT, "2x_Ani4Kv2_G6i2_Compact(3第2,3季).pth")),
        ("APISR", "2x_APISR_RRDB_GAN_generator(3時間vsr).pth", 2,
         os.path.join(LINUX_ROOT, "2x_APISR_RRDB_GAN_generator(3時間vsr).pth")),
    ],
}


def human_size(path):
    if not path or not os.path.isfile(path):
        return None
    return f"{os.path.getsize(path) / 1_048_576:.1f} MB"


def label(name, path):
    s = human_size(path)
    return f"{name} — {s}" if s else f"{name} — — (缺檔)"


def _scale_from_name(fn):
    """Derive upscale scale from filename prefix (2x_/4x_/8x_)."""
    m = re.match(r"^(\d+)x_", fn or "")
    return int(m.group(1)) if m else None


def list_models(kind):
    out = []
    for name, fn, scale, path in _ENTRIES.get(kind, []):
        if not os.path.isfile(path):
            path = None
        out.append({"name": name, "filename": fn, "download": None,
                    "scale": scale, "path": path, "size": human_size(path),
                    "label": label(name, path)})
    return out


def find_local(filename):
    for entries in _ENTRIES.values():
        for name, fn, scale, path in entries:
            if fn == filename and os.path.isfile(path):
                return path
    return None


def get_entry(kind, label_or_name):
    for e in list_models(kind):
        if (e["label"] == label_or_name or e["name"] == label_or_name
                or e["filename"] == label_or_name):
            return e
    return None


def ensure_model(filename, download_file=None, log=None):
    p = find_local(filename)
    if p:
        return p
    if log:
        log(f"[models] {filename} 本地找不到")
    return None