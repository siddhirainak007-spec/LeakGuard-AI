"""
Generates data/sample_statement.pdf with a 6-column transaction table
matching the exact pdfplumber table layout expected by StatementParser.parse_pdf().
"""

from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors

OUT_PDF = Path(__file__).resolve().parent / "sample_statement.pdf"

def generate_pdf():
    doc = SimpleDocTemplate(str(OUT_PDF), pagesize=letter, leftMargin=30, rightMargin=30, topMargin=30, bottomMargin=30)
    styles = getSampleStyleSheet()
    elements = []

    title = Paragraph("<b>HDFC Bank Statement - Transaction Summary</b>", styles["Title"])
    elements.append(title)
    elements.append(Spacer(1, 15))

    data = [
        ["Date", "Description", "Ref No", "Deposit (Cr)", "Withdrawal (Dr)", "Balance"],
        # Monthly Netflix
        ["2026-01-05", "Netflix Entertainment", "TXN1001", "0.00", "649.00", "45200.00"],
        ["2026-02-05", "Netflix Entertainment", "TXN1002", "0.00", "649.00", "44551.00"],
        ["2026-03-05", "Netflix Entertainment", "TXN1003", "0.00", "649.00", "43902.00"],
        ["2026-04-05", "Netflix Entertainment", "TXN1004", "0.00", "649.00", "43253.00"],
        ["2026-05-05", "Netflix Entertainment", "TXN1005", "0.00", "649.00", "42604.00"],
        # Spotify with price change
        ["2026-01-10", "Spotify Premium", "TXN2001", "0.00", "119.00", "42485.00"],
        ["2026-02-10", "Spotify Premium", "TXN2002", "0.00", "119.00", "42366.00"],
        ["2026-03-10", "Spotify Premium", "TXN2003", "0.00", "119.00", "42247.00"],
        ["2026-04-10", "Spotify Premium", "TXN2004", "0.00", "139.00", "42108.00"],
        ["2026-05-10", "Spotify Premium", "TXN2005", "0.00", "139.00", "41969.00"],
        # Annual Amazon Prime
        ["2025-05-15", "Amazon Prime Membership", "TXN3001", "0.00", "1499.00", "40470.00"],
        ["2026-05-15", "Amazon Prime Membership", "TXN3002", "0.00", "1499.00", "38971.00"],
        # Monthly ChatGPT Plus
        ["2026-01-01", "ChatGPT Plus Subscription", "TXN4001", "0.00", "1999.00", "36972.00"],
        ["2026-02-01", "ChatGPT Plus Subscription", "TXN4002", "0.00", "1999.00", "34973.00"],
        ["2026-03-01", "ChatGPT Plus Subscription", "TXN4003", "0.00", "1999.00", "32974.00"],
        ["2026-04-01", "ChatGPT Plus Subscription", "TXN4004", "0.00", "1999.00", "30975.00"],
        # Urban Yoga Studio (no keyword match, ML pattern test)
        ["2026-01-12", "Urban Yoga Studio Pass", "TXN5001", "0.00", "1500.00", "29475.00"],
        ["2026-02-12", "Urban Yoga Studio Pass", "TXN5002", "0.00", "1500.00", "27975.00"],
        ["2026-03-12", "Urban Yoga Studio Pass", "TXN5003", "0.00", "1500.00", "26475.00"],
        ["2026-04-12", "Urban Yoga Studio Pass", "TXN5004", "0.00", "1500.00", "24975.00"],
        # Discretionary non-subscriptions
        ["2026-01-08", "Swiggy Food Delivery", "TXN6001", "0.00", "450.00", "24525.00"],
        ["2026-01-22", "Swiggy Food Delivery", "TXN6002", "0.00", "280.00", "24245.00"],
        ["2026-02-03", "Swiggy Food Delivery", "TXN6003", "0.00", "620.00", "23625.00"],
        ["2026-01-15", "Uber India Rides", "TXN7001", "0.00", "185.00", "23440.00"],
        ["2026-02-02", "Uber India Rides", "TXN7002", "0.00", "430.00", "23010.00"],
        ["2026-01-20", "Reliance Digital Electronics", "TXN8001", "0.00", "4599.00", "18411.00"],
        ["2026-02-11", "Apollo Pharmacy Medicines", "TXN9001", "0.00", "340.00", "18071.00"],
    ]

    t = Table(data, colWidths=[70, 160, 60, 80, 90, 80])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#6342d8")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 9),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('ALIGN', (3, 0), (-1, -1), 'RIGHT'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ('FONTSIZE', (0, 1), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
    ]))
    elements.append(t)
    doc.build(elements)
    print(f"Generated sample statement PDF at: {OUT_PDF}")

if __name__ == "__main__":
    generate_pdf()
