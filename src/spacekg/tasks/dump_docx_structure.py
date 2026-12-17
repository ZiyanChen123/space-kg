"""Dump DOCX structure: headings, paragraphs, tables in body order."""
import sys
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

def iter_block_items(parent):
    from docx.oxml.ns import qn
    body = parent.element.body
    for child in body.iterchildren():
        if child.tag == qn('w:p'):
            yield Paragraph(child, parent)
        elif child.tag == qn('w:tbl'):
            yield Table(child, parent)

def main(path):
    doc = Document(path)
    idx = 0
    for block in iter_block_items(doc):
        idx += 1
        if isinstance(block, Paragraph):
            text = block.text.strip()
            style = block.style.name if block.style is not None else ''
            if not text:
                continue
            marker = '[H]' if style.lower().startswith(('heading', '标题')) else '   '
            print(f'{idx:04d} {marker} [{style}] {text}')
        else:
            nrow = len(block.rows)
            ncol = len(block.columns)
            head = ' | '.join(c.text.strip().replace('\n', ' ') for c in block.rows[0].cells)
            print(f'{idx:04d} [T] table {nrow}x{ncol} :: {head[:200]}')

if __name__ == '__main__':
    main(sys.argv[1])