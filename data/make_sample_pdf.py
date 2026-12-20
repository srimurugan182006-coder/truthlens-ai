from pathlib import Path
from pypdf import PdfWriter

output_path = Path(__file__).resolve().parent / "sample_notice.pdf"
writer = PdfWriter()
writer.add_blank_page(width=595, height=842)
writer.add_metadata({"/Title": "Sample Notice"})

# pypdf writes empty pages cleanly; to add real extractable text, install reportlab or use a real PDF
writer.write(output_path)
print(f"Created {output_path}")
