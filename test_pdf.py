from pypdf import PdfReader

reader = PdfReader("documents/tcs_clean.pdf")

print("Total pages:", len(reader.pages))

for i, page in enumerate(reader.pages[:5]):
    text = page.extract_text() or ""
    print(f"Page {i+1}: {len(text)} characters")
    print(text[:200])