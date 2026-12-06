"""本機測試。執行：pytest -q
真實模型測試（EasyOCR、faster-whisper tiny）預設跳過，需 RUN_REAL=1 且已安裝套件、可連網下載模型。"""
import csv
import json
import os
import subprocess
from pathlib import Path

import pymupdf as fitz
import pytest
from PIL import Image, ImageDraw

import batch_core as bc


class MockReader:
    """模擬 EasyOCR；可設定第 N 次呼叫丟出 KeyboardInterrupt 模擬中斷。"""
    def __init__(self, interrupt_at=None):
        self.calls, self.interrupt_at = 0, interrupt_at

    def readtext(self, img):
        self.calls += 1
        if self.calls == self.interrupt_at:
            raise KeyboardInterrupt  # BaseException：不會被單檔失敗處理吃掉，等同整個 session 被切
        return [(None, "你好 hello", 0.9), (None, "world", 0.7)]


def make_inputs(d):
    d.mkdir()
    for n in ("a", "b", "c"):
        Image.new("RGB", (60, 30), "white").save(d / f"{n}.png")
    doc = fitz.open()  # 兩頁 PDF，頁面內放圖片（模擬掃描檔）
    for _ in range(2):
        page = doc.new_page()
        page.insert_image(page.rect, filename=str(d / "a.png"))
    doc.save(d / "scan.pdf")
    return d


def test_srt_format():
    s = bc.to_srt([{"start": 0, "end": 1.5, "text": " 哈囉 "}, {"start": 3661.007, "end": 3662, "text": "x"}])
    assert s == "1\n00:00:00,000 --> 00:00:01,500\n哈囉\n\n2\n01:01:01,007 --> 01:01:02,000\nx\n\n"


def test_resume_after_interrupt(tmp_path):
    inp, out = make_inputs(tmp_path / "in"), tmp_path / "out"
    r1 = MockReader(interrupt_at=3)  # 排序後：a.png, b.png, c.png, scan.pdf → 第3檔中斷
    with pytest.raises(KeyboardInterrupt):
        bc.run_ocr(inp, out, r1)
    done = json.loads((out / "progress.json").read_text())["done"]
    assert len(done) == 2 and (out / "a.txt").exists() and not (out / "c.txt").exists()

    r2 = MockReader()
    st = bc.run_ocr(inp, out, r2)
    assert st["skipped"] == 2 and st["processed"] == 2 and st["failed"] == 0
    assert r2.calls == 1 + 2  # c.png(1頁)+scan.pdf(2頁)；a、b 沒有重做

    st3 = bc.run_ocr(inp, out, MockReader())  # 全部完成後再跑：全略過
    assert st3["skipped"] == 4 and st3["processed"] == 0

    rows = list(csv.reader(open(out / "ocr_summary.csv", encoding="utf-8-sig")))
    assert rows[0] == ["檔名", "頁碼", "文字", "平均信心"] and len(rows) == 1 + 5
    assert rows[1][3] == "0.8" and (out / "ocr_summary.xlsx").exists()


def test_failure_isolated_and_retried(tmp_path):
    inp, out = make_inputs(tmp_path / "in"), tmp_path / "out"
    (inp / "bad.png").write_bytes(b"not an image")
    st = bc.run_ocr(inp, out, MockReader())
    assert st["failed"] == 1 and st["processed"] == 4
    assert "bad.png" in (out / "errors.csv").read_text(encoding="utf-8-sig")
    assert len(json.loads((out / "progress.json").read_text())["done"]) == 4
    (inp / "bad.png").unlink()
    Image.new("RGB", (10, 10)).save(inp / "bad.png")  # 修好後重跑：只重做它
    st = bc.run_ocr(inp, out, MockReader())
    assert st["processed"] == 1 and st["skipped"] == 4


def test_modified_file_is_redone(tmp_path):
    inp, out = make_inputs(tmp_path / "in"), tmp_path / "out"
    bc.run_ocr(inp, out, MockReader())
    Image.new("RGB", (99, 99)).save(inp / "a.png")  # 大小變了 → 鍵不同
    st = bc.run_ocr(inp, out, MockReader())
    assert st["processed"] == 1


def test_same_name_in_subfolders_no_clobber(tmp_path):
    inp = tmp_path / "in"
    for sub in ("x", "y"):
        (inp / sub).mkdir(parents=True)
        Image.new("RGB", (20, 20)).save(inp / sub / "p.png")
    bc.run_ocr(inp, tmp_path / "out", MockReader())
    assert (tmp_path / "out" / "x__p.txt").exists() and (tmp_path / "out" / "y__p.txt").exists()


class FakeSeg:
    def __init__(self, s, e, t): self.start, self.end, self.text = s, e, t


class FakeWhisper:
    def __init__(self): self.calls = 0
    def transcribe(self, path, language=None):
        self.calls += 1
        return iter([FakeSeg(0, 1, "你好"), FakeSeg(1, 2.5, "世界")]), None


def test_whisper_resume_mock(tmp_path):
    inp = tmp_path / "in"; inp.mkdir()
    for n in ("a", "b"):
        (inp / f"{n}.wav").write_bytes(b"x")
    m = FakeWhisper()
    bc.run_whisper(inp, tmp_path / "out", m)
    st = bc.run_whisper(inp, tmp_path / "out", m)
    assert m.calls == 2 and st["skipped"] == 2
    assert "00:00:01,000 --> 00:00:02,500" in (tmp_path / "out" / "a.srt").read_text()
    assert len(list(csv.reader(open(tmp_path / "out" / "whisper_summary.csv", encoding="utf-8-sig")))) == 5


real = pytest.mark.skipif(os.environ.get("RUN_REAL") != "1", reason="設 RUN_REAL=1 才跑（需網路下載模型）")


@real
def test_real_whisper_tiny_cpu(tmp_path):
    """真實 faster-whisper tiny（CPU int8）+ ffmpeg 合成音（無 TTS，內容非語音，只驗證流程）。"""
    inp = tmp_path / "in"; inp.mkdir()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
                    str(inp / "tone.wav")], check=True)
    try:
        model = bc.load_whisper("tiny", gpu=False)
    except Exception as e:  # 通常是下載模型失敗
        pytest.skip(f"無法載入 tiny 模型：{type(e).__name__}: {e}")
    st = bc.run_whisper(inp, tmp_path / "out", model, "zh")
    assert st["failed"] == 0 and st["processed"] == 1
    assert (tmp_path / "out" / "tone.srt").exists() and (tmp_path / "out" / "tone.txt").exists()
    print("SRT 內容：", repr((tmp_path / "out" / "tone.srt").read_text()))


@real
def test_real_easyocr(tmp_path):
    """真實 EasyOCR（CPU）。未安裝或模型下載失敗則 skip。"""
    pytest.importorskip("easyocr")
    inp = tmp_path / "in"; inp.mkdir()
    img = Image.new("RGB", (500, 120), "white")
    ImageDraw.Draw(img).text((20, 40), "HELLO OCR 12345", fill="black", font_size=40)
    img.save(inp / "t.png")
    try:
        reader = bc.make_easyocr_reader(gpu=False)
    except Exception as e:
        pytest.skip(f"無法建立 EasyOCR：{type(e).__name__}: {e}")
    bc.run_ocr(inp, tmp_path / "out", reader)
    txt = (tmp_path / "out" / "t.txt").read_text().upper()
    print("OCR 結果：", repr(txt))
    assert "12345" in txt  # 辨識準確度不是本測試重點（實測 O 曾被讀成 0）


def test_write_csv_has_bom_escape(tmp_path):
    bc.write_csv(tmp_path / "a.csv", ["x"], [["中"]])
    assert (tmp_path / "a.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    assert "﻿" not in open(bc.__file__, encoding="utf-8").read().replace("\\ufeff", "")


def test_demo_script_runs(tmp_path, monkeypatch, capsys):
    """demo 一個指令跑完且輸出不含本機路徑。"""
    import runpy
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(Path(__file__).parent / "scripts" / "demo.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "略過（已完成）" in out and "meeting.srt" in out and "/tmp" not in out
