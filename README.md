# Colab 批次 OCR + Whisper 模板

**解決什麼**：接案時常要把一大批掃描 PDF／圖片轉成文字、或把一批錄音轉成逐字稿，但 Colab 會斷線、單檔可能壞掉。這個模板提供可「斷點續跑」的批次流程（EasyOCR 繁中＋英文、faster-whisper），斷線後重跑只做沒做完的檔案，壞檔只記錄不中斷整批。

> English version below: [English](#english)

## Demo

```bash
pip install -r requirements-dev.txt
python scripts/demo.py
```
**所有資料皆為虛構**，OCR／Whisper 以 mock 取代（不需 GPU、不需網路）。完整輸出見 [`docs/demo-output.txt`](docs/demo-output.txt)，節錄：

```
### 第一次：OCR 跑到第 3 個檔案時模擬斷線
[3/4] 處理 menu.png
!! 連線中斷（模擬）
### 第二次：重跑，已完成的檔案自動略過；壞檔只記錄不中斷
[1/4] 略過（已完成）invoice_001.png
[4/4] 處理 zz_broken.png
   失敗：UnidentifiedImageError: ...
總檔數 4｜本次處理 1｜略過 2｜失敗 1
```

## 功能
- 掃描 PDF（PyMuPDF 轉圖，不需 poppler）與圖片 → EasyOCR（`ch_tra`+`en`），輸出每檔 `.txt` 與 `ocr_summary.csv`／`.xlsx`
- 音檔／影片 → faster-whisper，輸出 `.srt`、`.txt`、`whisper_summary.csv`
- 斷點續跑：每檔完成即原子寫入 `progress.json`（鍵＝相對路徑＋大小＋修改時間），檔案被改過會重做
- 單檔失敗寫入 `errors.csv`，不中斷整批；修好後重跑只重試失敗檔
- 筆記本由腳本產生，內嵌的程式與 `batch_core.py` 一致（`build_notebook.py --check`）

| 檔案 | 說明 |
|---|---|
| `batch_ocr_whisper.ipynb` | 上傳到 Colab 使用（**由腳本產生，勿手改**） |
| `batch_core.py` | 核心邏輯（純 Python，可本機測試） |
| `build_notebook.py` | 由 `batch_core.py` 產生筆記本；`--check` 檢查是否一致 |
| `scripts/demo.py` | 假資料 demo |
| `test_batch_core.py` | 測試（作者自己撰寫） |

## 怎麼跑
**本機測試**
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
.venv/bin/python build_notebook.py --check
```
真實模型測試（EasyOCR、faster-whisper tiny）預設跳過；要跑需 `pip install -r requirements.txt`、有 ffmpeg、可連網下載模型，並設 `RUN_REAL=1`。

**在 Colab 使用**
1. 在自己的 Google Drive 建專屬資料夾，內含 `input/`，放入待處理檔案。
2. 上傳 `batch_ocr_whisper.ipynb` 到 Colab，執行階段類型選 GPU。
3. 改第一個 cell 的 `DRIVE_ROOT`、`MODE`（ocr / whisper / both）、`WHISPER_MODEL`（small / medium / large-v3）。
4. 全部執行並授權掛載 Drive；結果在 `output/ocr/`、`output/whisper/`。
5. 結束後「執行階段 → 中斷連線並刪除執行階段」。

改邏輯時：改 `batch_core.py` → `python build_notebook.py`（需 nbformat）→ 重新上傳筆記本。要整批重來，刪除對應輸出資料夾的 `progress.json`。

## 怎麼部署
沒有伺服器可部署：這是 Colab 筆記本，交付方式是把 `.ipynb` 給使用者上傳到自己的 Colab，或放在其 Drive 開啟。需要常駐或排程請改用其他架構（見下）。

## 限制與沒驗證的地方
- **沒有在真實 Colab、GPU、Google Drive 上執行過。** `drive.mount`、`%%writefile`、`float16`／CUDA 相容性、`pip install` 在最新 Colab 映像上的相容性、Drive FUSE 上 `os.replace`／`fsync` 行為，皆未驗證。
- 測試為作者自行撰寫：斷點、失敗隔離、檔案變更重做、同名檔不覆蓋等以 mock 驗證；真實 EasyOCR／Whisper 只在本機 CPU 手動跑過流程，**未驗證辨識品質**（Whisper 僅用合成音，輸出為空；沒測過真實繁中掃描件與真實語音）。
- Drive 同步可能延遲；執行階段被強制中斷時，最後幾檔輸出可能沒同步，重跑會重做（安全方向）。
- 多頁 TIFF 只處理第一頁；不處理 EXIF 旋轉；`MODE="both"` 與 medium／large-v3 未測。
- `av<17` 的釘版是本機（faster-whisper 1.2.1）遇到不相容後加的，Colab 上是否需要未驗證。
- 運算單元消耗與連線時限依方案與 GPU 而異，請以 Colab 官方說明為準（未查證，上線前請核對），本文不列數字。
- 不適合：文字型 PDF（直接抽字即可）、需 24 小時常駐、需保證完成時間、機密資料（先評估資料外送風險）。
- 隱私：客戶資料只放在自己 Drive 的隔離資料夾；交付後刪除輸入／輸出（含垃圾桶）並結束工作階段；程式碼中不要放金鑰。

## 授權
MIT，見 [LICENSE](LICENSE)。

---

<a id="english"></a>
# Colab Batch OCR + Whisper Template (English)

**What it solves**: Freelance jobs often involve turning a pile of scanned PDFs/images into text, or recordings into transcripts, while Colab disconnects and single files can be corrupt. This template runs batch OCR (EasyOCR, Traditional Chinese + English) and transcription (faster-whisper) with **resumable progress**: after a disconnect, rerunning only processes what is unfinished, and a bad file is logged without stopping the batch.

## Demo
```bash
pip install -r requirements-dev.txt
python scripts/demo.py
```
**All data is fictional**, and OCR/Whisper are replaced by mocks (no GPU or network). Full output: [`docs/demo-output.txt`](docs/demo-output.txt). It simulates a disconnect on the 3rd file, then a rerun that skips finished files and records the corrupt one in `errors.csv`.

## Features
- Scanned PDFs (PyMuPDF, no poppler) and images → EasyOCR; per-file `.txt` plus `ocr_summary.csv`/`.xlsx`
- Audio/video → faster-whisper; `.srt`, `.txt`, `whisper_summary.csv`
- Resume: `progress.json` is written atomically after each file (key = relative path + size + mtime); modified files are redone
- Per-file failures go to `errors.csv`; rerun retries only failed files
- The notebook is generated from `batch_core.py` (`build_notebook.py --check` verifies they match)

## How to run
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
.venv/bin/python build_notebook.py --check
```
Real-model tests (EasyOCR, faster-whisper tiny) are skipped by default; they need `pip install -r requirements.txt`, ffmpeg, network access for model downloads, and `RUN_REAL=1`.

On Colab: put files in `input/` inside a dedicated Drive folder, upload `batch_ocr_whisper.ipynb`, select a GPU runtime, edit the first cell (`DRIVE_ROOT`, `MODE`, `WHISPER_MODEL`), run all, then disconnect and delete the runtime.

## Deployment
Nothing to deploy server-side: hand the `.ipynb` to the user to open in their own Colab. For always-on or scheduled jobs, use a different architecture.

## Limitations / not verified
- **Never run on real Colab, GPU, or Google Drive.** `drive.mount`, `%%writefile`, `float16`/CUDA compatibility, `pip install` on current Colab images, and Drive FUSE behaviour of `os.replace`/`fsync` are unverified.
- Tests are written by the author. Resume/failure-isolation logic is tested with mocks; real EasyOCR/Whisper were only exercised for flow on local CPU. **Recognition quality is not validated** (Whisper only got a synthetic tone, producing empty output; no real Chinese scans or speech tested).
- Drive sync may lag; a forced disconnect can lose the last outputs and they will be redone on rerun.
- Multi-page TIFF: first page only; no EXIF rotation; `MODE="both"` and medium/large-v3 untested.
- Colab compute-unit costs and session limits vary by plan; not verified — check Colab's official docs before use.
- Not suitable for text-based PDFs (extract text directly), 24/7 services, guaranteed completion times, or confidential data without a risk review.

## License
MIT — see [LICENSE](LICENSE).
