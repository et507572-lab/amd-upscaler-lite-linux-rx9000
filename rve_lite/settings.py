"""Persistent settings (JSON, stored next to the app)."""
import json
import os

DEFAULTS = {
    "interpolate_model": "RIFE 4.26-full (Custom, Portable)",
    "interpolate_factor": 2.0,
    "denoise_model": None,        # Linux registry 冇 denoise/decompress 模型
    "decompress_model": None,
    "upscale_model": "AnimeJaNai HD V3.1 Sharp1 Balanced (ONNX)",
    "use_interpolate": True,
    "use_denoise": False,        # B2 路線：唔用修復
    "use_decompress": False,
    "use_upscale": True,
    "resolution_multiplier": 2.0,
    "tiling": True,
    "tilesize": 512,
    "ensemble": False,
    "rife_drba": True,            # DRBA 插幀（2026-12-29 用戶定案：預設開，配 RIFE 4.26-full）
    "rife_drba_div": 4,           # DRBA flow/DRM 解像度：1=full, 2=1/2, 4=1/4（預設；快約 5%）
    "pytorch_gpu_id": 0,
    "encoder": {
        "video": "libx265",
        "speed": "superfast",
        "quality": 18.0,
        "container": "mkv",
        "pix_fmt": "yuv420p10le",
        "audio": "copy_audio",
        "audio_bitrate": "192k",
        "subtitle": "copy_subtitle",
    },
    "segment_seconds": 600,
    "single_pass": False,
    "engine": "native",
    "use_migraphx": True,         # MIGraphX fp16 upscale v2 NV12-direct（2026-12-29 預設開；720p+ 生效，細幀 fallback torch）
    "migx_tune": "default",       # MIGraphX compile 調優：default / exhaustive / fusion / exhaustive+fusion
    "migx_winograd": True,        # MIGRAPHX_ENABLE_WINOGRAD=1（V3.1 Sharp1 實測畫質無實際下降；可選 false 關）
    "vram_fraction": 0.8,
    "frame_yield_ms": 0.0,
    "edge_aa": 0.0,            # ONNX NV12-direct model 忽略 AA（edge_aa>0 會 log 警告）；預設關
    "sharp": 0,                # unsharp mask %（0 = 關；同舊 settings 冇此 key 時 pipeline 行為一致）
    "dedup_mse": 3,            # 1/4 luma MSE threshold（越低越少誤判近重複、畫質越接近全處理）
    "dedup_mode": "只放大",    # dedup 時只 skip upscale、RIFE 照跑
    "keep_intermediate": True,
    "safe_mode_no_cache": False,
    "alloc_expandable": False,
    "winograd_find": True,        # MIOPEN_FIND_MODE=NORMAL（RIFE conv 一齊 benchmark Winograd solvers；首次 tune 較慢、入 cache）
    "preview_play": True,
    "last_jobs": [],
}


def _deep_update(base, extra):
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


class Settings:
    def __init__(self, path: str):
        self.path = path
        self.data = json.loads(json.dumps(DEFAULTS))
        self.load()

    def load(self):
        if os.path.isfile(self.path):
            try:
                with open(self.path, encoding="utf-8") as f:
                    saved = json.load(f)
                _deep_update(self.data, saved)
            except (json.JSONDecodeError, OSError, UnicodeDecodeError):
                pass

    def save(self):
        d = os.path.dirname(self.path)
        if d:
            os.makedirs(d, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)

    def get(self, key, default=None):
        cur = self.data
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def set(self, key, value):
        cur = self.data
        parts = key.split(".")
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = value
        self.save()
