import importlib.util
pkgs = ['PyPDF2', 'pdfplumber', 'fitz', 'pdfminer', 'docx', 'openpyxl', 'pandas']
for p in pkgs:
    found = importlib.util.find_spec(p) is not None
    print(f"{p}: {'YES' if found else 'NO'}")
