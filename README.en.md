# RVE-Lite

A Linux-native video enhancement tool for anime: **RIFE frame interpolation + 2× AI upscaling** with a PySide6 GUI.
Runs on an AMD RX 9070 XT (gfx1201) via ROCm + MIGraphX. Measured 720p → 1440p 48fps end-to-end at **66–67 fps**.

---

## Features

- **Interpolation**: RIFE 4.26-full (Custom, Portable), 2×; optional DRBA (streaming-reuse CUDAGraph, div 1/2/4)
- **Upscaling**: AnimeJaNai HD V3.1 Sharp1 Balanced (ONNX fp16 + fused NV12) via MIGraphX NV12 ctypes runner; optional Sharp1 Performance, AniScale2S (pth fallback route)
- **Frame dedup**: skip duplicate frames (off / upscale only / interpolation only / both; MSE threshold, default 3 "upscale only")
- **Single-pass mode** (interpolate + upscale only) / **segmented mode** (0 / 5 / 10 / 20 / 30 min) with `job.json` resume support
- **Render queue**: single file or whole folder batch, duplicate detection, remove selected, clear queue; rows marked done automatically
- **10-second test render**: validate GPU overclock stability (refused while a render is already running)
- **Live preview**: while rendering, the right-hand pane shows the latest rendered frame every 2 s (RVE style); optional playback after completion
- **Encoding**: libx265 (CPU, default superfast CRF16) or AMF hardware encoding (av1_amf / hevc_amf, experimental)
- **Settings protection**: opening the app never rewrites `settings.json`; only actual control changes are saved

## Requirements

| Item | Version / path |
|---|---|
| OS | Linux x86_64 (native Ubuntu, tested on kernel 7.3.9) |
| GPU | AMD gfx1201 (RX 9070 XT); coexists with the iGPU |
| Python | 3.14 (`~/桌面/RVE-engine/.venv101`) |
| PyTorch | 2.16.0+rocm10.1 |
| MIGraphX | 2.18.0+rocm10.1.0 |
| PySide6 | 6.12.x |
| ffmpeg | ffmpeg on PATH (tested 7.0.2 static) |

## Quick start

```bash
$HOME/桌面/RVE-engine/.venv101/bin/python "$HOME/桌面/RVE lite/main.py"
```

- Desktop launcher: `~/桌面/RVE-Lite.desktop` (double-click)
- UI self-test: `... main.py --selftest-ui` (offscreen, prints `ui ok`)
- Headless e2e (bypasses the GUI, uses the GPU):

```bash
python main.py --selftest-e2e input.mkv
python main.py --selftest-e2e --resume some_output.mkv   # resume the newest unfinished job
```

## Project layout

```
main.py                     entry point, _apply_env (MIOpen / MIGraphX env)
rve_lite/
  ui_main.py                PySide6 main window (General / Encoder Options / Render Queue / Advanced / Logs)
  pipeline.py               prepare / run: segmentation, resume, native render, concat + remux
  engine.py                 native pipeline (decode → RIFE/DRBA → upscale → NV12 → x265 pipe)
  rife_model.py             RIFE 4.26-full + Frame10 HIP graph
  drba.py                   DRBA (streaming reuse CUDAGraph)
  migx_upscaler.py          MIGraphX NV12 ctypes runner (pth and ONNX wrappers)
  models_registry.py        model list (LINUX_ROOT = ~/桌面/RVE-engine)
  settings.py               defaults (DEFAULTS) and settings.json read/write
  ffmpeg_utils.py           probe / split / remux_final (bt709 tags)
  caches.py                 cache paths / clearing
tests/                      pytest unit tests (84 passed / 5 skipped)
更新日誌.md                  changelog (latest v0.9.2, Traditional Chinese)
還原說明.txt                 restore points and step-by-step rollback
對比測試記錄.txt              benchmark history
已知問題與失敗實驗.txt         known issues and failed experiments
待辦事項.md                  todo list and decisions
```

## Defaults (v0.9.x, `DEFAULTS` in `settings.py`)

> A fresh install (no `settings.json`) starts from this table; the author's tuned file (mp4, no segmentation, 320k, single_pass true) stays on the desktop and is not in the repo.

| Key | Default | Notes |
|---|---|---|
| `interpolate_model` | RIFE 4.26-full (Custom, Portable) | interpolation model |
| `interpolate_factor` | 2 | integer factors only |
| `upscale_model` | AnimeJaNai HD V3.1 Sharp1 Balanced (ONNX) | 2× upscale, fused NV12 |
| `resolution_multiplier` | 2.0 | output scale |
| `single_pass` | false | single-pass mode; the author's settings use true |
| `engine` | native | native pipeline (alternative: backend) |
| `use_migraphx` | true | MIGraphX fp16 upscale |
| `migx_winograd` | false | Winograd (off by default: measured 11–20% slower on when forced on, 2026-12-30; set true to enable) |
| `winograd_find` | true | `MIOPEN_FIND_MODE=NORMAL` |
| `rife_drba` / `rife_drba_div` | true / 2 | DRBA at 1/2 resolution |
| `edge_aa` | 0.0 | ignored on the ONNX NV12 path |
| `sharp` | 0 | unsharp mask % (0 = off) |
| `dedup_mse` / `dedup_mse_rife` / `dedup_mode` | 3 / 1 / 只放大 (upscale only) | duplicate frames: separate thresholds for upscale and RIFE (0 = off for that stage); author settings use `兩個` (3 / 1) |
| `segment_seconds` | 600 | 10-minute segments (0 = none; author's settings use 0) |
| `encoder` | libx265 / superfast / CRF16 / mkv / yuv420p10le / 320k | audio and subtitle copy (author uses mp4) |
| `preview_play` | true | play preview after completion |

## Measured performance (prof10: 720p → 1440p 48fps, 479 frames, x265 superfast CRF18)

| Case | Time | Speed | Notes |
|---|---|---|---|
| prof10 full pipeline | 7.17–7.26 s | **66–67 fps** | VRAM 724–803 MB |
| quicktest (dedup hit 58%) | 4.85 s | ~100 fps | dedup-off control: 66.4 fps |
| x265 solo (faster) | — | 66.9 fps | previous default |
| x265 solo (superfast) | — | 100.1 fps | current default |
| MIGraphX upscale (NV12 fused) | ~5.5 s | — | RIFE/DRBA ~1.9 s |

Bottleneck: **x265 CPU encoding** end-to-end (AI runs on the GPU) plus total GPU compute; further speedups require encoder tuning.

## Notes

- Model files live in `~/桌面/RVE-engine` (`LINUX_ROOT` in `models_registry.py`); changing the location requires editing that constant.
- The first model / MIGraphX load compiles kernels (MIOpen tuning; 1–2 minutes on a cold cache), then hits the cache.
- **Encoders**: `libx265` (CPU) is the default; `hevc_amf` caused driver resets when run alongside ROCm compute, and `av1_amf` has colour-tag issues — both are experimental.
- **Preview**: frame grabs use CPU-only ffmpeg decoding (`-threads 1`, `nice 19`, once every 2 s), measured at 0.02 s wall / 0.07 s CPU per grab, and never touch the discrete GPU.
- Disable Winograd with `MIGRAPHX_ENABLE_WINOGRAD=0` or `migx_winograd=false`; disable graph capture with `RVELITE_RIFE_GRAPH=0` / `RVELITE_DRBA_GRAPH=0`.
- This build targets native Linux only (the Windows RVE-Lite is a separate codebase).

## Tests

```bash
cd "$HOME/桌面/RVE lite"
QT_QPA_PLATFORM=offscreen <venv>/bin/python -m pytest -q
# 84 passed, 5 skipped (skips: missing 720p test clip, Windows case-sensitivity assumption)
```

> `.venv101` does not ship pytest; use another environment's pytest or `pip install pytest`.

## Documentation

- [更新日誌.md](更新日誌.md) — changelog (Traditional Chinese)
- [還原說明.txt](還原說明.txt)
- [對比測試記錄.txt](對比測試記錄.txt)
- [已知問題與失敗實驗.txt](已知問題與失敗實驗.txt)
- [待辦事項.md](待辦事項.md)

## License

MIT License, see [LICENSE](LICENSE).

## Credits

RIFE (hzwer), AnimeJaNai HD (TheAnimeScripter ecosystem), DRBA (Dynamically Refined Blending Algorithm), MIGraphX, ROCm. Model weights belong to their respective authors; this project is for personal video processing only.
