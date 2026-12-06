"""假資料 demo：一個指令跑完整流程，不需網路、GPU、模型。
用法：python scripts/demo.py
所有檔案與辨識結果皆為虛構；以 mock 取代 EasyOCR／faster-whisper，
重點展示「批次、斷點續跑、單檔失敗隔離、彙整輸出」。
"""
import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402

import batch_core as bc  # noqa: E402

FAKE_TEXT = {"invoice_001": "（虛構）收據 編號 A-001 金額 1200 元",
             "invoice_002": "（虛構）收據 編號 A-002 金額 560 元",
             "menu": "（虛構）今日特餐 牛肉麵 150"}


class DemoReader:
    """模擬 EasyOCR：依圖片寬度回傳不同的虛構文字。"""
    def __init__(self, interrupt_at=None):
        self.calls, self.interrupt_at = 0, interrupt_at

    def readtext(self, img):
        self.calls += 1
        if self.calls == self.interrupt_at:
            raise KeyboardInterrupt  # 模擬 Colab 連線被切斷
        key = {100: "invoice_001", 110: "invoice_002", 120: "menu"}.get(img.shape[1], "menu")
        return [(None, FAKE_TEXT[key], 0.91)]


class DemoWhisper:
    class Seg:
        def __init__(self, s, e, t): self.start, self.end, self.text = s, e, t

    def transcribe(self, path, language=None):
        return iter([self.Seg(0, 2.0, "（虛構）大家好，歡迎來到會議"), self.Seg(2.0, 4.5, "（虛構）今天討論三件事")]), None


def main():
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)  # 用相對路徑，輸出不洩漏本機路徑
        inp, out = Path("input"), Path("output")
        inp.mkdir()
        for name, w in (("invoice_001", 100), ("invoice_002", 110), ("menu", 120)):
            Image.new("RGB", (w, 40), "white").save(inp / f"{name}.png")
        (inp / "zz_broken.png").write_bytes(b"not an image")  # 故意壞檔
        (inp / "meeting.wav").write_bytes(b"fake")          # 假音檔（mock 不解碼）

        print("### 第一次：OCR 跑到第 3 個檔案時模擬斷線")
        try:
            with contextlib.redirect_stderr(io.StringIO()):  # 隱藏 traceback
                bc.run_ocr(inp, out / "ocr", DemoReader(interrupt_at=3))
        except KeyboardInterrupt:
            print("!! 連線中斷（模擬）")
        print("\n### 第二次：重跑，已完成的檔案自動略過；壞檔只記錄不中斷")
        with contextlib.redirect_stderr(io.StringIO()):
            st = bc.run_ocr(inp, out / "ocr", DemoReader())
        bc.print_summary(st)
        print("\n### Whisper（mock 模型）")
        st = bc.run_whisper(inp, out / "whisper", DemoWhisper())
        bc.print_summary(st)
        print("\n### 輸出檔案")
        for p in sorted(out.rglob("*")):
            if p.is_file() and "_rows" not in p.parts:
                print(" ", p.relative_to(out).as_posix())
        print("\n### ocr_summary.csv")
        print((out / "ocr" / "ocr_summary.csv").read_text(encoding="utf-8-sig"))
        print("### meeting.srt")
        print((out / "whisper" / "meeting.srt").read_text(encoding="utf-8"))
        print("### errors.csv（時間欄位已省略）")
        for line in (out / "ocr" / "errors.csv").read_text(encoding="utf-8-sig").splitlines():
            print("  ", line.split(",", 1)[-1])


if __name__ == "__main__":
    main()
