"""從 batch_core.py 產生 batch_ocr_whisper.ipynb，避免筆記本與模組內容漂移。
用法：python build_notebook.py        （產生）
      python build_notebook.py --check （檢查現有 ipynb 內嵌的程式碼與 batch_core.py 一致）
"""
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).parent
CORE = (HERE / "batch_core.py").read_text(encoding="utf-8")
NB_PATH = HERE / "batch_ocr_whisper.ipynb"

CONFIG = '''# ===== 設定區（只需改這一格）=====
DRIVE_ROOT   = "/content/drive/MyDrive/客戶案件_專屬資料夾"  # 自己 Drive 內的隔離資料夾
INPUT_DIR    = f"{DRIVE_ROOT}/input"     # 放待處理的 PDF/圖片/音檔
OUTPUT_DIR   = f"{DRIVE_ROOT}/output"    # 結果與 progress.json、errors.csv 都在這

MODE         = "ocr"        # "ocr"、"whisper" 或 "both"（兩者輸出分別在 output/ocr、output/whisper）
WHISPER_MODEL = "small"     # small / medium / large-v3（越大越準、越慢、越吃 VRAM）
WHISPER_LANG  = "zh"        # 語言代碼；設 None 讓模型自動偵測
PDF_DPI       = 200         # 掃描 PDF 轉圖解析度；越高越準但越慢
'''

MOUNT = '''from google.colab import drive
drive.mount("/content/drive")
import os
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
n_in = len(os.listdir(INPUT_DIR))
print("輸入資料夾：", INPUT_DIR, "| 項目數：", n_in)
if n_in == 0:
    raise RuntimeError("輸入資料夾是空的（或 DRIVE_ROOT 沒改成自己的資料夾）：請把檔案放進 input/ 或修正第一格路徑。")'''

GPU = '''!nvidia-smi
import batch_core
HAS_GPU = batch_core.check_gpu()'''

INSTALL = '''# Colab 已內建 torch；其餘視需要安裝
!pip install -q easyocr pymupdf faster-whisper "av<17" openpyxl'''

RUN = '''import batch_core, os
all_stats = {}
if MODE in ("ocr", "both"):
    reader = batch_core.make_easyocr_reader(gpu=HAS_GPU)
    all_stats["ocr"] = batch_core.run_ocr(INPUT_DIR, os.path.join(OUTPUT_DIR, "ocr"), reader, dpi=PDF_DPI)
if MODE in ("whisper", "both"):
    model = batch_core.load_whisper(WHISPER_MODEL, HAS_GPU)
    all_stats["whisper"] = batch_core.run_whisper(INPUT_DIR, os.path.join(OUTPUT_DIR, "whisper"), model, WHISPER_LANG)'''

END = '''for name, st in all_stats.items():
    print(f"\\n### {name}")
    batch_core.print_summary(st)
drive.flush_and_unmount()  # 把寫入 Drive 的結果確實同步，再結束工作階段
print("Drive 已同步並卸載；可以結束執行階段。")'''

INTRO = """# 批次 OCR + Whisper
1. 改第一格的 Drive 路徑與參數 → 2. 執行階段選 GPU → 3. 全部執行。
中途斷線可直接重跑，已完成的檔案會自動略過（progress.json）。
**做完請「執行階段 → 中斷連線並刪除執行階段」。處理完成後請自行刪除 Drive 內的客戶資料。**

若安裝格之後出現 numpy／opencv「binary incompatibility」之類錯誤：「執行階段 → 重新啟動工作階段」後，從第三格（掛載 Drive）重跑即可（此情況為已知常見現象，未在本模板實測）。"""

CORE_MARK = "%%writefile batch_core.py\n"


def build():
    nb = new_notebook()
    nb.metadata = {"accelerator": "GPU", "colab": {"provenance": []},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}}
    nb.cells = [
        new_code_cell(CONFIG),
        new_markdown_cell(INTRO),
        new_code_cell(MOUNT),
        new_code_cell(INSTALL),
        new_code_cell(CORE_MARK + CORE),
        new_code_cell(GPU),
        new_code_cell(RUN),
        new_code_cell(END),
    ]
    nbformat.validate(nb)
    nbformat.write(nb, NB_PATH)


def check():
    nb = nbformat.read(NB_PATH, as_version=4)
    embedded = [c.source for c in nb.cells if c.source.startswith(CORE_MARK)]
    return len(embedded) == 1 and embedded[0] == CORE_MARK + CORE


if __name__ == "__main__":
    if "--check" in sys.argv:
        ok = check()
        print("一致" if ok else "不一致：請重新執行 build_notebook.py")
        sys.exit(0 if ok else 1)
    build()
    print("已產生", NB_PATH)
