"""Create small sample slide decks (PDF and PPTX) used by tests and the demo UI."""
from __future__ import annotations

from pathlib import Path

SAMPLE_PAGES = [
    [
        "Machine Learning — Lecture 1",
        "Definition: Machine learning is a field of study that gives computers the ability to learn without being explicitly programmed.",
        "Example: Email spam filtering learns to label messages as spam or not spam.",
    ],
    [
        "Supervised Learning",
        "Definition: Supervised learning is a type of learning where a model maps inputs to outputs using labelled examples.",
        "Formula: y = f(x)",
        "Example: Predicting house prices from labelled historical sales data.",
    ],
    [
        "Thank you",
        "Questions?",
    ],
]


def make_pdf(path: Path) -> Path:
    from reportlab.lib.pagesizes import landscape, letter
    from reportlab.pdfgen import canvas

    path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(path), pagesize=landscape(letter))
    width, height = landscape(letter)
    for lines in SAMPLE_PAGES:
        y = height - 80
        for line in lines:
            c.drawString(60, y, line[:110])
            y -= 28
        c.showPage()
    c.save()
    return path


def make_pptx(path: Path) -> Path:
    from pptx import Presentation
    from pptx.util import Inches, Pt

    path.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    layout = prs.slide_layouts[5]  # title only
    for i, lines in enumerate(SAMPLE_PAGES, start=1):
        slide = prs.slides.add_slide(layout)
        title = slide.shapes.title
        title.text = lines[0]
        body = slide.shapes.add_textbox(Inches(0.6), Inches(1.8), Inches(8.5), Inches(4))
        tf = body.text_frame
        tf.word_wrap = True
        for j, line in enumerate(lines[1:]):
            para = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
            para.text = line
            para.font.size = Pt(18)
    prs.save(path)
    return path


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "samples"
    print(make_pdf(out / "ml_intro.pdf"))
    print(make_pptx(out / "ml_intro.pptx"))
