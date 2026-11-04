"""Embed bundled TrueType fonts so PDF text renders consistently across viewers."""
from pathlib import Path
import matplotlib
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

def register_report_fonts():
    folder=Path(matplotlib.get_data_path())/'fonts'/'ttf'
    for name,file in [('Helvetica','DejaVuSans.ttf'),('Helvetica-Bold','DejaVuSans-Bold.ttf'),('Helvetica-Oblique','DejaVuSans-Oblique.ttf'),('Helvetica-BoldOblique','DejaVuSans-BoldOblique.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(folder/file)))
    pdfmetrics.registerFontFamily('Helvetica',normal='Helvetica',bold='Helvetica-Bold',italic='Helvetica-Oblique',boldItalic='Helvetica-BoldOblique')
