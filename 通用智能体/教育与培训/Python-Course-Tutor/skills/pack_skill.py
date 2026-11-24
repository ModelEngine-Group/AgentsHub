#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 Skill 上传包 python-course-tutor.zip（仅标准库）。"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "python-course-tutor"
OUT = ROOT / "python-course-tutor.zip"

files = sorted(p for p in SRC.rglob("*") if p.is_file())
assert any(p.name == "SKILL.md" for p in files), "SKILL.md 缺失"

with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for p in files:
        z.write(p, f"python-course-tutor/{p.relative_to(SRC).as_posix()}")

with zipfile.ZipFile(OUT) as z:
    bad = z.testzip()
    assert bad is None, f"zip 损坏: {bad}"
    names = z.namelist()

print(f"OK: {OUT.name} ({OUT.stat().st_size} bytes)")
for n in names:
    print(f"  - {n} ({z.getinfo(n).file_size} bytes)")
