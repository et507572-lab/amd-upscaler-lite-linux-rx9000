# RVE-Lite

Linux 原生的動畫影片增強工具：**RIFE 補幀 + 2× AI 放大**，PySide6 圖形介面。
在 AMD RX 9070 XT（gfx1201）上以 ROCm + MIGraphX 執行，實測 720p→1440p 48fps 全程約 **66–67 fps**。

> English version: [README.en.md](README.en.md)

---

## 功能

- **補幀**：RIFE 4.26-full（Custom, Portable）2×，可選 DRBA（streaming-reuse CUDAGraph、div 1/2/4）
- **放大**：AnimeJaNai HD V3.1 Sharp1 Balanced（ONNX fp16 + fused NV12），MIGraphX NV12 一體化 ctypes runner；可選 Sharp1 Performance、AniScale2S（pth 備用路線）
- **Frame Dedup**：重複畫格 skip（模式：關／只放大／只補幀／兩個；門檻 MSE 可調，預設 3 只放大）
- **單段模式**（只補幀＋放大）／**分段**（0／5／10／20／30 分鐘）＋ `job.json` 斷點續跑
- **佇列**：單檔或整個資料夾批次、重複偵測、移除選中、清空隊列；完成後自動標 done
- **10 秒試跑**：驗證超頻穩定性（render 進行中會被拒絕）
- **預覽**：渲染中每 2 秒在右側顯示最新已渲染畫格（RVE 式）；完成後可另行播放
- **編碼**：libx265（CPU，預設 superfast CRF16）或 AMF 硬編碼（av1_amf／hevc_amf，實驗性）
- **設定保護**：開啟 App 不會重寫 `settings.json`，只有真正改動控件才存檔

## 系統需求

| 項目 | 版本／路徑 |
|---|---|
| OS | Linux x86_64（原生 Ubuntu，實測 kernel 7.3.9） |
| GPU | AMD gfx1201（RX 9070 XT）；iGPU 內顯亦可共處 |
| Python | 3.14（`~/桌面/RVE-engine/.venv101`） |
| PyTorch | 2.16.0+rocm10.1 |
| MIGraphX | 2.18.0+rocm10.1.0 |
| PySide6 | 6.12.x |
| ffmpeg | PATH 上的 ffmpeg（實測 7.0.2 static） |

## 快速開始

```bash
$HOME/桌面/RVE-engine/.venv101/bin/python "$HOME/桌面/RVE lite/main.py"
```

- 桌面捷徑：`~/桌面/RVE-Lite.desktop`（雙擊開啟）
- 介面自我測試：`... main.py --selftest-ui`（offscreen，輸出 `ui ok`）
- 命令列 e2e（不經 GUI，會用 GPU）：

```bash
python main.py --selftest-e2e 輸入影片.mkv
python main.py --selftest-e2e --resume 某個輸出.mkv   # 續跑最近一個未完成 job
```

## 專案結構

```
main.py                     入口、_apply_env（MIOpen / MIGraphX env）
rve_lite/
  ui_main.py                PySide6 主視窗（General / Encoder Options / Render Queue / Advanced / Logs）
  pipeline.py               prepare／run：分段、續跑、native 渲染、concat + remux
  engine.py                 原生管線（decode → RIFE/DRBA → upscale → NV12 → x265 pipe）
  rife_model.py             RIFE 4.26-full + Frame10 HIP graph
  drba.py                   DRBA（streaming reuse CUDAGraph）
  migx_upscaler.py          MIGraphX NV12 ctypes runner（pth 與 ONNX 兩種 wrapper）
  models_registry.py        模型清單（LINUX_ROOT = ~/桌面/RVE-engine）
  settings.py               預設值（DEFAULTS）與 settings.json 讀寫
  ffmpeg_utils.py           probe／split／remux_final（bt709 標籤）
  caches.py                 快取路徑／清除
tests/                      pytest 單元測試（84 passed / 5 skipped）
更新日誌.md                 版本記錄（最新 v0.9.2）
還原說明.txt                 還原點與逐步回滾方法
對比測試記錄.txt             歷次實測數據
已知問題與失敗實驗.txt        試過而無效的路線
待辦事項.md                 待辦與已決議事項
```

## 預設設定（v0.9.x，`settings.py` 的 DEFAULTS）

> 新安裝（未有 `settings.json`）時用下表值；作者調校後的設定（mp4、不分段、320k、single_pass true）在桌面的 `settings.json`，未入 repo。

| Key | 預設 | 說明 |
|---|---|---|
| `interpolate_model` | RIFE 4.26-full (Custom, Portable) | 補幀模型 |
| `interpolate_factor` | 2 | 只支援整數倍 |
| `upscale_model` | AnimeJaNai HD V3.1 Sharp1 Balanced (ONNX) | 2× 放大，fused NV12 |
| `resolution_multiplier` | 2.0 | 輸出倍率 |
| `tiling` / `tilesize` | false / 512 | 分塊（預設關） |
| `single_pass` | false | 單段模式（只跑補幀＋放大）；作者自己的設定用 true |
| `engine` | native | 原生管線（另：backend） |
| `use_migraphx` | true | MIGraphX fp16 放大 |
| `debug_timing` | false | true 時 engine 額外 log `[engine][debug]`：各階段 per-frame ms、rife/up 呼叫次數、put/wr_write/enc_wait 等待時間 |
| `span_nhwc` | true | 自訂 SPAN NHWC HIP kernels（只支援 1280×720；false 或非此解像度自動 fallback MIGX） |
| `migx_winograd` | false | Winograd（2026-12-30 實測預設關閉較快 11–20%；可設 true 開） |
| `winograd_find` | true | `MIOPEN_FIND_MODE=NORMAL` |
| `rife_drba` / `rife_drba_div` | true / 2 | DRBA 1/2 解像度 |
| `edge_aa` | 0.0 | ONNX NV12 路線忽略 |
| `sharp` | 0 | unsharp mask %（0＝關） |
| `dedup_mse` / `dedup_mse_rife` / `dedup_mode` | 3 / 1 / 只放大 | 重複畫格：放大與補幀（RIFE）分開門檻，0＝該階段不做 dedup；作者設定用 `兩個`（3／1） |
| `segment_seconds` | 600 | 10 分鐘分段（0＝不分段；作者設定用 0） |
| `encoder` | libx265 / superfast / CRF16 / mkv / yuv420p10le / 320k | 音訊、字幕 copy（作者設定用 mp4） |
| `preview_play` | true | 完成後播放預覽 |

## 實測效能（prof10：720p→1440p 48fps，479 frames，x265 superfast CRF18）

| 情境 | 時間 | 速度 | 備註 |
|---|---|---|---|
| prof10 全流程 | 7.17–7.26 s | **66–67 fps** | VRAM 724–803 MB |
| quicktest（dedup 命中 58%） | 4.85 s | ~100 fps | dedup 關閉對照 66.4 fps |
| x265 solo（faster） | — | 66.9 fps | 舊預設 |
| x265 solo（superfast） | — | 100.1 fps | 現預設 |
| MIGraphX upscale（NV12 fused） | ~5.5 s | — | RIFE/DRBA ~1.9 s |

瓶頸：全程為 **x265 CPU 編碼**（AI 部分在 GPU）＋ GPU 總運算量；再加速需調 encoder preset。

## 注意事項

- 模型檔放在 `~/桌面/RVE-engine`（`models_registry.py` 的 `LINUX_ROOT`）；換路徑要同時改該常數。
- 首次載入模型／MIGraphX 會 compile（MIOpen tuning，冷機可達 1–2 分鐘），之後有快取。
- **編碼器**：預設 `libx265` 為 CPU 編碼；`hevc_amf` 曾與 ROCm 運算同時跑導致驅動閃退，`av1_amf` 有色彩標籤問題，兩者屬實驗性。
- **預覽**：抽格用 ffmpeg 純 CPU 解碼（`-threads 1`、`nice 19`、每 2 秒一次），實測單次 0.02 s wall／0.07 s CPU，不佔用獨顯。
- `MIGRAPHX_ENABLE_WINOGRAD=0` 或 `migx_winograd=false` 可關 Winograd；`RVELITE_RIFE_GRAPH=0`、`RVELITE_DRBA_GRAPH=0` 可關對應 CUDA graph。
- 本建置只支援 Linux 原生（Windows 版 RVE-Lite 為另一份程式）。

## 測試

```bash
cd "$HOME/桌面/RVE lite"
QT_QPA_PLATFORM=offscreen <venv>/bin/python -m pytest -q
# 84 passed, 5 skipped（skip：缺少 720p 測試片、Windows 大小寫假設）
```

> `.venv101` 未安裝 pytest；可用系統／其他環境的 pytest，或 `pip install pytest`。

## 相關文件

- [更新日誌.md](更新日誌.md)
- [還原說明.txt](還原說明.txt)
- [對比測試記錄.txt](對比測試記錄.txt)
- [已知問題與失敗實驗.txt](已知問題與失敗實驗.txt)
- [待辦事項.md](待辦事項.md)

## 授權

MIT License，見 [LICENSE](LICENSE)。

## 致謝

RIFE（hzwer）、AnimeJaNai HD（TheAnimeScripter 生態）、DRBA（Dynamically Refined Blending Algorithm）、MIGraphX、ROCm。模型權重屬各自原作者，本專案只作個人影片處理用途。
