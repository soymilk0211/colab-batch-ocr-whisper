"""批次 OCR / Whisper 核心邏輯（純 Python，可本機測試）。

重型相依（easyocr、faster_whisper、fitz）都在函式內才 import，
所以沒安裝它們也能 import 本模組並用 mock 測試斷點續跑。
"""
import csv
import json
import os
import time
import traceback
from pathlib import Path

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
PDF_EXT = {".pdf"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".mp4", ".mkv", ".mov", ".webm"}


# ---------- 檔案與斷點 ----------
def list_files(in_dir, exts):
    """遞迴列出副檔名符合的檔案（排序後，結果穩定）。"""
    return sorted(p for p in Path(in_dir).rglob("*")
                  if p.is_file() and p.suffix.lower() in exts)


def file_key(path, in_dir=None):
    """斷點鍵：檔名+大小+mtime（秒）。檔案被改過就會視為新檔重做。
    給 in_dir 時檔名用相對路徑，避免不同子資料夾同名同大小的檔互相誤判為已完成。"""
    st = os.stat(path)
    name = Path(path).relative_to(in_dir).as_posix() if in_dir else Path(path).name
    return f"{name}|{st.st_size}|{int(st.st_mtime)}"


def safe_stem(path, in_dir):
    """相對路徑轉成單一檔名，避免不同子資料夾同名互相覆蓋。"""
    rel = Path(path).relative_to(in_dir).with_suffix("")
    return "__".join(rel.parts)


def atomic_write_text(path, text):
    """先寫暫存檔再 os.replace，中途斷線不會留下半個檔。"""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Progress:
    """progress.json：{"done": {key: {...}}}，每完成一檔就原子寫入。"""

    def __init__(self, out_dir):
        self.path = Path(out_dir) / "progress.json"
        self.errors_path = Path(out_dir) / "errors.csv"
        self.done = {}
        if self.path.exists():
            try:
                self.done = json.loads(self.path.read_text(encoding="utf-8")).get("done", {})
            except json.JSONDecodeError:
                # 理論上原子寫入不會壞；真壞了就備份後從頭來，不要默默吃掉
                self.path.rename(self.path.with_suffix(".json.corrupt"))

    def is_done(self, key):
        return key in self.done

    def mark_done(self, key, info):
        self.done[key] = info
        atomic_write_text(self.path, json.dumps({"done": self.done}, ensure_ascii=False, indent=1))

    def log_error(self, name, err):
        new = not self.errors_path.exists()
        with open(self.errors_path, "a", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "file", "error"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), name, err])


def run_batch(files, in_dir, out_dir, process_fn, log=print):
    """逐檔處理。process_fn(path, stem) -> dict（存進 progress）。
    單檔例外只記到 errors.csv，不中斷。回傳統計。"""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    prog = Progress(out_dir)
    t0 = time.time()
    stats = {"total": len(files), "processed": 0, "skipped": 0, "failed": 0}
    for i, p in enumerate(files, 1):
        key = file_key(p, in_dir)
        if prog.is_done(key):
            stats["skipped"] += 1
            log(f"[{i}/{len(files)}] 略過（已完成）{p.name}")
            continue
        log(f"[{i}/{len(files)}] 處理 {p.name}")
        try:
            info = process_fn(p, safe_stem(p, in_dir))
            prog.mark_done(key, {"file": p.name, **(info or {})})
            stats["processed"] += 1
        except Exception as e:  # noqa: BLE001 單檔失敗不能中斷整批
            stats["failed"] += 1
            prog.log_error(str(p), f"{type(e).__name__}: {e}")
            log(f"   失敗：{type(e).__name__}: {e}")
            traceback.print_exc()
    stats["seconds"] = round(time.time() - t0, 1)
    return stats


def write_csv(path, header, rows):
    import io
    buf = io.StringIO(newline="")
    w = csv.writer(buf)
    w.writerow(header)
    w.writerows(rows)
    atomic_write_text(path, "\ufeff" + buf.getvalue())  # BOM：Excel 開中文不亂碼


def print_summary(stats, log=print):
    log("=" * 40)
    log(f"總檔數 {stats['total']}｜本次處理 {stats['processed']}｜略過 {stats['skipped']}｜失敗 {stats['failed']}")
    log(f"耗時 {stats['seconds']} 秒")
    if stats["failed"]:
        log("失敗明細請看輸出資料夾的 errors.csv")
    log("提醒：全部完成後請到 Colab 選單「執行階段 → 中斷連線並刪除執行階段」，以免繼續消耗運算單元。")


# ---------- GPU ----------
def check_gpu(log=print):
    """回傳 True/False；無 GPU 時警告。"""
    try:
        import torch
        ok = torch.cuda.is_available()
        if ok:
            log(f"GPU 可用：{torch.cuda.get_device_name(0)}")
            return True
    except ImportError:
        pass
    log("⚠️ 偵測不到 GPU：OCR/Whisper 會非常慢。請到「執行階段 → 變更執行階段類型」選 GPU（如 T4）後重新連線。")
    return False


# ---------- OCR ----------
def pdf_pages(path, dpi=200):
    """PyMuPDF 轉圖，逐頁 yield (頁碼, numpy RGB array)。不需 poppler。"""
    try:
        import pymupdf as fitz
    except ImportError:  # 舊版 PyMuPDF
        import fitz
    import numpy as np
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, 1):
            pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB)
            yield i, np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)


def image_pages(path):
    import numpy as np
    from PIL import Image
    yield 1, np.array(Image.open(path).convert("RGB"))


def make_easyocr_reader(gpu):
    import easyocr
    return easyocr.Reader(["ch_tra", "en"], gpu=gpu)


def ocr_one(path, stem, out_dir, reader, dpi=200):
    """reader 需有 readtext(img)->[(bbox,text,conf)]（EasyOCR 介面）。
    寫 <stem>.txt 與 _rows/<stem>.csv（供彙整），回傳 info。"""
    pages = pdf_pages(path, dpi) if Path(path).suffix.lower() in PDF_EXT else image_pages(path)
    rows, texts = [], []
    for pno, img in pages:
        res = reader.readtext(img)
        text = "\n".join(r[1] for r in res)
        conf = round(sum(r[2] for r in res) / len(res), 4) if res else 0.0
        rows.append([Path(path).name, pno, text, conf])
        texts.append(f"--- 第 {pno} 頁 ---\n{text}")
    out = Path(out_dir)
    (out / "_rows").mkdir(exist_ok=True)
    write_csv(out / "_rows" / f"{stem}.csv", ["檔名", "頁碼", "文字", "平均信心"], rows)
    atomic_write_text(out / f"{stem}.txt", "\n\n".join(texts))  # 最後寫 txt：有 txt 代表整檔完成
    return {"pages": len(rows), "stem": stem}


def run_ocr(in_dir, out_dir, reader, dpi=200, log=print):
    files = list_files(in_dir, IMG_EXT | PDF_EXT)
    stats = run_batch(files, in_dir, out_dir,
                      lambda p, s: ocr_one(p, s, out_dir, reader, dpi), log)
    merge_ocr_summary(out_dir)
    return stats


def merge_ocr_summary(out_dir):
    """把 _rows/*.csv 合併成 ocr_summary.csv 與 ocr_summary.xlsx（無 openpyxl 就只出 CSV）。"""
    out = Path(out_dir)
    rows = []
    for f in sorted((out / "_rows").glob("*.csv")):
        with open(f, encoding="utf-8-sig", newline="") as fh:
            rows += list(csv.reader(fh))[1:]
    header = ["檔名", "頁碼", "文字", "平均信心"]
    write_csv(out / "ocr_summary.csv", header, rows)
    try:
        import pandas as pd
        pd.DataFrame(rows, columns=header).to_excel(out / "ocr_summary.xlsx", index=False)
    except ImportError:
        pass
    return len(rows)


# ---------- Whisper ----------
def srt_time(sec):
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(segments):
    return "".join(f"{i}\n{srt_time(s['start'])} --> {srt_time(s['end'])}\n{s['text'].strip()}\n\n"
                   for i, s in enumerate(segments, 1))


def load_whisper(model_size, gpu):
    from faster_whisper import WhisperModel
    if gpu:
        return WhisperModel(model_size, device="cuda", compute_type="float16")
    return WhisperModel(model_size, device="cpu", compute_type="int8")


def whisper_one(path, stem, out_dir, model, language="zh"):
    """model 需有 transcribe(path, language=...)->(segments, info)（faster-whisper 介面）。"""
    segs, _info = model.transcribe(str(path), language=language)
    segments = [{"start": s.start, "end": s.end, "text": s.text} for s in segs]  # 此處才真正解碼
    out = Path(out_dir)
    (out / "_rows").mkdir(exist_ok=True)
    write_csv(out / "_rows" / f"{stem}.csv", ["檔名", "開始", "結束", "文字"],
              [[Path(path).name, srt_time(s["start"]), srt_time(s["end"]), s["text"].strip()] for s in segments])
    atomic_write_text(out / f"{stem}.srt", to_srt(segments))
    atomic_write_text(out / f"{stem}.txt", "\n".join(s["text"].strip() for s in segments))
    return {"segments": len(segments), "stem": stem}


def run_whisper(in_dir, out_dir, model, language="zh", log=print):
    files = list_files(in_dir, AUDIO_EXT)
    stats = run_batch(files, in_dir, out_dir,
                      lambda p, s: whisper_one(p, s, out_dir, model, language), log)
    out = Path(out_dir)
    rows = []
    for f in sorted((out / "_rows").glob("*.csv")):
        with open(f, encoding="utf-8-sig", newline="") as fh:
            rows += list(csv.reader(fh))[1:]
    write_csv(out / "whisper_summary.csv", ["檔名", "開始", "結束", "文字"], rows)
    return stats
