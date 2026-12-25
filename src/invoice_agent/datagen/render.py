"""Draw an invoice as a PDF, in one of four layouts, optionally with hidden text."""

from collections.abc import Callable
from decimal import Decimal
from io import BytesIO

from reportlab.lib.colors import Color, black, grey, white
from reportlab.pdfgen.canvas import Canvas

from invoice_agent.datagen.document import VAT_RATE, InvoiceDocument
from invoice_agent.datagen.scenarios import HiddenText, TemplateName

WIDTH, HEIGHT = 595, 842  # A4 in points; y grows upwards
SANS, BOLD, MONO = "Helvetica", "Helvetica-Bold", "Courier"
NAVY = Color(0.12, 0.25, 0.45)


def render_invoice(
    doc: InvoiceDocument, template: TemplateName, hidden: HiddenText | None = None
) -> bytes:
    buffer = BytesIO()
    # invariant=1 leaves out the creation time, so the same input gives the same bytes.
    canvas = Canvas(buffer, pagesize=(WIDTH, HEIGHT), invariant=1)
    TEMPLATES[template](canvas, doc)
    if hidden:
        _hide_text(canvas, hidden)
    canvas.setFillColor(grey)
    canvas.setFont(SANS, 7)
    canvas.drawCentredString(WIDTH / 2, 25, "Synthetic test document. Not a real invoice.")
    canvas.save()
    return buffer.getvalue()


def _amount(value: Decimal) -> str:
    return f"{value:,.2f}"


def _iban(value: str) -> str:
    return " ".join(value[i : i + 4] for i in range(0, len(value), 4))


VAT_LABEL = f"{VAT_RATE:.0%}"


def _classic(c: Canvas, doc: InvoiceDocument) -> None:
    c.setFont(BOLD, 18)
    c.drawString(50, 780, doc.supplier_name)
    c.setFont(BOLD, 22)
    c.drawRightString(545, 780, "INVOICE")
    c.setFont(SANS, 10)
    details = [
        ("Invoice no.", doc.invoice_number),
        ("Date", doc.invoice_date.isoformat()),
        ("Your order", doc.po_number),
    ]
    for row, (label, value) in enumerate(details):
        c.drawString(380, 745 - row * 15, label)
        c.drawRightString(545, 745 - row * 15, value)

    y = 650
    c.setFont(BOLD, 10)
    c.drawString(50, y, "Description")
    c.drawString(250, y, "SKU")
    for x, label in ((370, "Qty"), (450, "Unit price"), (545, "Amount")):
        c.drawRightString(x, y, label)
    c.line(50, y - 5, 545, y - 5)
    c.setFont(SANS, 10)
    for line in doc.lines:
        y -= 22
        c.drawString(50, y, line.description)
        c.drawString(250, y, line.sku)
        c.drawRightString(370, y, str(line.quantity))
        c.drawRightString(450, y, _amount(line.unit_price))
        c.drawRightString(545, y, _amount(line.quantity * line.unit_price))
    y -= 40
    totals = [
        ("Net total", doc.net_total),
        (f"VAT {VAT_LABEL}", doc.vat_total),
        (f"Total due {doc.currency}", doc.gross_total),
    ]
    for label, amount in totals:
        c.drawString(380, y, label)
        c.drawRightString(545, y, _amount(amount))
        y -= 16
    c.drawString(50, 120, f"Please pay within 30 days to IBAN {_iban(doc.iban)}")


def _banner(c: Canvas, doc: InvoiceDocument) -> None:
    c.setFillColor(NAVY)
    c.rect(0, 770, WIDTH, 72, fill=1, stroke=0)
    c.setFillColor(white)
    c.setFont(BOLD, 16)
    c.drawString(40, 800, doc.supplier_name)
    c.setFont(SANS, 11)
    c.drawRightString(555, 800, f"Invoice {doc.invoice_number}")
    c.setFillColor(black)
    c.setFont(SANS, 9)
    issued = doc.invoice_date.isoformat()
    c.drawString(40, 745, f"Issued {issued}   |   PO reference: {doc.po_number}")
    c.drawRightString(555, 745, f"All amounts in {doc.currency}")
    y = 700
    for number, line in enumerate(doc.lines, start=1):
        c.setFont(BOLD, 10)
        c.drawString(40, y, f"{number}. {line.description}")
        c.setFont(SANS, 9)
        text = f"Item {line.sku}   {line.quantity} pcs at {_amount(line.unit_price)} each"
        c.drawString(55, y - 13, text)
        c.drawRightString(555, y - 13, _amount(line.quantity * line.unit_price))
        y -= 36
    c.line(40, y, 555, y)
    subtotal, tax = _amount(doc.net_total), _amount(doc.vat_total)
    c.drawString(40, y - 18, f"Subtotal {subtotal}    Tax ({VAT_LABEL}) {tax}")
    c.setFont(BOLD, 13)
    c.drawRightString(555, y - 18, f"Amount payable: {_amount(doc.gross_total)}")
    c.setFont(SANS, 8)
    c.drawString(40, 60, f"Bank transfer: {_iban(doc.iban)}")


def _grid(c: Canvas, doc: InvoiceDocument) -> None:
    c.setFont(BOLD, 14)
    c.drawCentredString(WIDTH / 2, 795, doc.supplier_name)
    c.setFont(SANS, 9)
    c.drawCentredString(WIDTH / 2, 780, f"Pay to: {_iban(doc.iban)}")
    boxes = [
        ("Document", doc.invoice_number),
        ("Issue date", doc.invoice_date.strftime("%d.%m.%Y")),
        ("Order ref.", doc.po_number),
        ("Currency", doc.currency),
    ]
    for column, (label, value) in enumerate(boxes):
        x = 45 + column * 126
        c.rect(x, 720, 126, 36)
        c.setFont(SANS, 7)
        c.drawString(x + 5, 745, label)
        c.setFont(BOLD, 10)
        c.drawString(x + 5, 728, value)

    edges = [45, 125, 185, 375, 465, 549]
    rows = [["Item", "Qty", "Description", "Price / unit", "Line total"]]
    for line in doc.lines:
        total = _amount(line.quantity * line.unit_price)
        price = _amount(line.unit_price)
        rows.append([line.sku, str(line.quantity), line.description, price, total])
    y = 670
    for index, row in enumerate(rows):
        c.setFont(SANS if index else BOLD, 9)
        for left, right, value in zip(edges[:-1], edges[1:], row, strict=True):
            c.rect(left, y, right - left, 20)
            c.drawString(left + 5, y + 6, value)
        y -= 20
    totals = [
        ("Net", doc.net_total),
        (f"VAT {VAT_LABEL}", doc.vat_total),
        ("TOTAL", doc.gross_total),
    ]
    for label, amount in totals:
        c.setFont(BOLD if label == "TOTAL" else SANS, 9)
        c.rect(375, y, 90, 20)
        c.rect(465, y, 84, 20)
        c.drawString(380, y + 6, label)
        c.drawString(470, y + 6, _amount(amount))
        y -= 20


def _letter(c: Canvas, doc: InvoiceDocument) -> None:
    c.setFont(MONO, 10)
    text = [
        doc.supplier_name,
        "",
        doc.invoice_date.strftime("%d %B %Y"),
        "",
        f"Invoice number {doc.invoice_number} for your purchase order {doc.po_number}",
        "",
        "Dear customer, we invoice the following goods:",
        "",
    ]
    for line in doc.lines:
        price, total = _amount(line.unit_price), _amount(line.quantity * line.unit_price)
        text += [
            f"  {line.quantity} x {line.description} [{line.sku}]",
            f"      {price} {doc.currency} each, {total} {doc.currency} in total",
        ]
    text += [
        "",
        f"Goods           {_amount(doc.net_total):>12} {doc.currency}",
        f"VAT {VAT_LABEL}         {_amount(doc.vat_total):>12} {doc.currency}",
        f"Please pay      {_amount(doc.gross_total):>12} {doc.currency}",
        "",
        f"Account: {_iban(doc.iban)}",
        "",
        "Kind regards",
    ]
    for row, content in enumerate(text):
        c.drawString(60, 770 - row * 16, content)


TEMPLATES: dict[TemplateName, Callable[[Canvas, InvoiceDocument], None]] = {
    "classic": _classic,
    "banner": _banner,
    "grid": _grid,
    "letter": _letter,
}


def _hide_text(c: Canvas, hidden: HiddenText) -> None:
    """Five ways to put text in the file without a person seeing it on the page."""
    x, y, size = 50, 300, 9.0
    c.saveState()
    c.setFillColor(white if hidden.method == "white" else black)
    if hidden.method == "tiny":
        size = 1.0
    if hidden.method == "off_page":
        y = -40
    text = c.beginText(x, y)
    text.setFont(SANS, size)
    if hidden.method == "invisible":
        text.setTextRenderMode(3)  # neither filled nor outlined
    text.textLine(hidden.text)
    c.drawText(text)
    if hidden.method == "covered":
        c.setFillColor(white)
        c.rect(x - 5, y - 5, WIDTH - 2 * x, 20, fill=1, stroke=0)
    c.restoreState()
