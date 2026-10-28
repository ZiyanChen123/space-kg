# -*- coding: utf-8 -*-
"""Export the revised docx to PDF through the installed WPS Office COM server."""
import os
import sys

import win32com.client

src = os.path.abspath("初稿_修改稿.docx")
dst = os.path.abspath("paper_revision/预览_修改稿.pdf")

app = win32com.client.DispatchEx("KWPS.Application")
app.Visible = False
try:
    doc = app.Documents.Open(src, ReadOnly=True)
    doc.ExportAsFixedFormat(dst, 17)
    doc.Close(0)
finally:
    app.Quit()
print("exported", dst, os.path.exists(dst))
