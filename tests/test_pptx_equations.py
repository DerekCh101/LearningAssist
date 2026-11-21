"""PowerPoint equations (Office Math) must be read, not silently dropped.

`python-pptx` exposes text runs only. An equation inserted with
Insert > Equation lives in a separate XML namespace, so without explicit
handling it vanishes and the slide looks like it has no maths on it at all.
"""

from __future__ import annotations

from lxml import etree

from app.ingestion.extract import extract_pptx

M = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def _equation(*fragments: str) -> str:
    body = "".join(fragments)
    return f'<m:oMathPara xmlns:m="{M}"><m:oMath>{body}</m:oMath></m:oMathPara>'


def test_office_equation_is_extracted(tmp_path):
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(0.5), Inches(1.0), Inches(8), Inches(1))
    box.text_frame.text = "The loss is"
    # L = 1/N  (a fraction, so a naive text scrape would read "1N")
    box.text_frame.paragraphs[0]._p.append(
        etree.fromstring(
            _equation(
                "<m:r><m:t>L = </m:t></m:r>",
                "<m:f><m:num><m:r><m:t>1</m:t></m:r></m:num>"
                "<m:den><m:r><m:t>N</m:t></m:r></m:den></m:f>",
            )
        )
    )
    path = tmp_path / "eq.pptx"
    prs.save(path)

    text = extract_pptx(path)[0].text
    assert "The loss is" in text
    assert "(1)/(N)" in text


def test_equation_only_slide_is_not_empty(tmp_path):
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(0.5), Inches(1.0), Inches(8), Inches(1))
    box.text_frame.paragraphs[0]._p.append(
        etree.fromstring(_equation("<m:r><m:t>k = 1</m:t></m:r>"))
    )
    path = tmp_path / "eq_only.pptx"
    prs.save(path)

    page = extract_pptx(path)[0]
    # Before this fix the slide extracted to an empty string and was skipped.
    assert page.text.strip() == "k = 1"


def test_plain_text_slides_are_unaffected(tmp_path):
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.shapes.add_textbox(
        Inches(0.5), Inches(1.0), Inches(8), Inches(1)
    ).text_frame.text = "A classifier assigns inputs to discrete labels."
    path = tmp_path / "plain.pptx"
    prs.save(path)

    assert "discrete labels" in extract_pptx(path)[0].text
