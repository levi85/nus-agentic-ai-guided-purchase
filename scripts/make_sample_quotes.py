"""Generate the sample supplier quotations in data/samples/ (fictional suppliers and prices).

Pure Python, no dependencies: writes small ASCII-only PDF files with standard Helvetica fonts.
Usage:  python scripts/make_sample_quotes.py [--out data/samples]
"""

from __future__ import annotations

import argparse
from pathlib import Path

GST_RATE = 0.09
BUYER = ["To: Procurement Office, Example Agency", "1 Example Road, Singapore 000001"]


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def pdf_bytes(lines: list[tuple[float, float, str, int, str]]) -> bytes:
    """lines: (x, y, font F1|F2, size, text). Returns a valid single-page A4 PDF."""
    stream = "".join(f"BT /{font} {size} Tf {x:.1f} {y:.1f} Td ({_esc(text)}) Tj ET\n"
                     for x, y, font, size, text in lines)
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
        "/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}endstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
    ]
    out, offsets = "%PDF-1.4\n", []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return out.encode("ascii")


def quote(supplier: str, address: str, ref: str, items: list[tuple[str, int, float]], lead: str,
          notes: list[str] | None = None) -> bytes:
    y = 790.0
    lines: list[tuple[float, float, str, int, str]] = []

    def put(text: str, x: float = 50, font: str = "F1", size: int = 10, dy: float = 16) -> None:
        nonlocal y
        lines.append((x, y, font, size, text))
        y -= dy

    put(supplier, font="F2", size=16, dy=18)
    put(address, dy=30)
    put("QUOTATION", font="F2", size=14, dy=22)
    put(f"Quotation No: {ref}")
    put("Quote Date: 2026-12-01")
    put("Valid until: 2027-01-31", dy=24)
    for b in BUYER:
        put(b)
    y -= 14
    for x, head in ((50, "Description"), (330, "Qty"), (390, "Unit Price (S$)"), (490, "Amount (S$)")):
        lines.append((x, y, "F2", 10, head))
    y -= 18
    subtotal = 0.0
    for desc, qty, unit in items:
        amount = qty * unit
        subtotal += amount
        for x, text in ((50, desc), (330, str(qty)), (390, f"{unit:,.2f}"), (490, f"{amount:,.2f}")):
            lines.append((x, y, "F1", 10, text))
        y -= 16
    gst = round(subtotal * GST_RATE, 2)
    y -= 10
    for label, value, font in (("Subtotal", subtotal, "F1"), ("GST 9%", gst, "F1"),
                               ("Grand Total (incl. GST)", subtotal + gst, "F2")):
        lines.append((330, y, font, 10, label))
        lines.append((490, y, font, 10, f"S$ {value:,.2f}"))
        y -= 16
    y -= 14
    put(f"Delivery lead time: {lead}")
    put("Payment terms: 30 days from invoice")
    for note in notes or []:
        put(note)
    y -= 10
    put("Prices in Singapore dollars. This quotation is illustrative sample data.", size=8)
    return pdf_bytes(lines)


SAMPLES = {
    "quote_laptops_period_contract.pdf": quote(
        "Lion City IT Supplies Pte Ltd", "10 Sample Street #05-01, Singapore 100010", "LC-Q-26-0412",
        [("Business Laptop 14-inch, 16GB RAM, 512GB SSD", 20, 1650.00)], "10 working days"),
    "quote_office_chairs_svp.pdf": quote(
        "Kampong Office Furniture", "22 Example Avenue, Singapore 200022", "KOF-2026-118",
        [("Ergonomic Office Chair with lumbar support", 12, 380.00)], "5 working days"),
    "quote_acoustic_panels_web_fallback.pdf": quote(
        "Quiet Spaces Interiors LLP", "8 Sample Crescent, Singapore 300008", "QSI-0099",
        [("Acoustic wall panels, fabric-wrapped, 1200 x 600 mm", 40, 95.00)], "3 weeks"),
    "quote_lab_reagents_restricted.pdf": quote(
        "Science Park Lab Supplies", "5 Example Science Park, Singapore 400005", "SPL-Q-7781",
        [("Sodium azide, reagent grade, 500 g", 2, 180.00), ("Buffer preparation kit", 4, 120.00)],
        "7 working days", ["Hazardous goods: SDS supplied with delivery."]),
    "quote_data_centre_tender.pdf": quote(
        "Merlion Systems Integration", "88 Sample Boulevard, Singapore 500088", "MSI-DC-2612",
        [("2U Rack Server, dual CPU, 256GB RAM", 8, 18500.00), ("48-port Network Switch", 4, 3200.00)],
        "8 weeks"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "samples"))
    out = Path(parser.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in SAMPLES.items():
        (out / name).write_bytes(data)
        print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
