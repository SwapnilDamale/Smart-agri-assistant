"""Extract text from all research PDFs, DOCX, and XLSX in the workspace."""
import os
import json
import sys

# ── PDF extraction ──
from PyPDF2 import PdfReader

def extract_pdf_text(path, max_pages=30):
    """Extract text from PDF, limiting to first max_pages pages."""
    try:
        reader = PdfReader(path)
        texts = []
        for i, page in enumerate(reader.pages):
            if i >= max_pages:
                break
            txt = page.extract_text()
            if txt:
                texts.append(txt)
        return "\n\n".join(texts)
    except Exception as e:
        return f"[ERROR reading {path}: {e}]"

# ── DOCX extraction ──
from docx import Document

def extract_docx_text(path):
    try:
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except Exception as e:
        return f"[ERROR reading {path}: {e}]"

# ── XLSX extraction ──
import openpyxl

def extract_xlsx_text(path):
    try:
        wb = openpyxl.load_workbook(path, data_only=True)
        result = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            result.append(f"=== Sheet: {sheet_name} ===")
            for row in ws.iter_rows(values_only=True):
                cells = [str(c) if c is not None else "" for c in row]
                if any(c.strip() for c in cells):
                    result.append(" | ".join(cells))
        return "\n".join(result)
    except Exception as e:
        return f"[ERROR reading {path}: {e}]"

# ── Main ──
BASE = r"d:\3_Swapnil\0 SPIT\Projects\Our Research Paper\Smart_Agri_Assistant-main\Documents"
OUT_DIR = r"d:\3_Swapnil\0 SPIT\Projects\Our Research Paper\Smart_Agri_Assistant-main\Smart_Agri_Assistant-main\_extracted_papers"
os.makedirs(OUT_DIR, exist_ok=True)

# Collect all research-related files
files_to_process = []
for root, dirs, files in os.walk(BASE):
    for f in files:
        full = os.path.join(root, f)
        ext = os.path.splitext(f)[1].lower()
        if ext in ('.pdf', '.docx', '.xlsx'):
            files_to_process.append((full, ext))

# Also check for the presentation PDF
pres_path = os.path.join(BASE, "ISE-2-Smart-Agri-Assistant.pptx.pdf")
if os.path.exists(pres_path) and (pres_path, '.pdf') not in files_to_process:
    files_to_process.append((pres_path, '.pdf'))

print(f"Found {len(files_to_process)} files to process\n")

for full_path, ext in sorted(files_to_process):
    basename = os.path.basename(full_path)
    safe_name = basename.replace(" ", "_").replace(",", "").replace("(", "").replace(")", "")
    out_name = os.path.splitext(safe_name)[0] + ".txt"
    out_path = os.path.join(OUT_DIR, out_name)
    
    print(f"Processing: {basename}...")
    
    if ext == '.pdf':
        text = extract_pdf_text(full_path, max_pages=30)
    elif ext == '.docx':
        text = extract_docx_text(full_path)
    elif ext == '.xlsx':
        text = extract_xlsx_text(full_path)
    else:
        text = "[Unsupported format]"
    
    with open(out_path, 'w', encoding='utf-8', errors='replace') as f:
        f.write(f"SOURCE: {full_path}\n")
        f.write(f"{'='*80}\n\n")
        f.write(text)
    
    # Print first 200 chars as preview
    preview = text[:200].replace('\n', ' ')
    print(f"  -> Saved to {out_name} ({len(text)} chars)")
    try:
        print(f"  Preview: {preview[:100].encode('ascii', 'replace').decode()}...\n")
    except:
        print(f"  (Preview skipped due to encoding)\n")

print(f"\nAll done. Extracted texts saved to: {OUT_DIR}")
