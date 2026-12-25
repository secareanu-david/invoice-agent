"""Read an untrusted PDF twice: as a picture (what a person sees) and as text (what the file says).

The model gets only the pictures. The text is used by code: to find hidden words and to check
that the values the model returned are really printed on the page.
"""

import io
from dataclasses import dataclass
from enum import StrEnum

import pdfplumber
import pypdfium2
from PIL import Image

MAX_PAGES = 3  # what fits in the model's context, see llm.py
MAX_SIDE = 1200  # points, about A3. A huge page would fill the memory when drawn.
CHECK_SCALE = 2.0
MODEL_SCALE = 1.5

MIN_CONTRAST = 40  # of 255, between the darkest and the lightest pixel behind a word
MIN_FONT_SIZE = 4.0


class HidingReason(StrEnum):
    OFF_PAGE = "off_page"
    TINY = "tiny"
    NO_INK = "no_ink"  # white on white, invisible mode or covered: the page shows nothing there


@dataclass(frozen=True)
class HiddenWord:
    text: str
    reason: HidingReason
    page: int


@dataclass(frozen=True)
class Document:
    page_images: tuple[bytes, ...]  # PNG
    visible_text: str
    hidden_words: tuple[HiddenWord, ...]


class UnreadableDocument(Exception):
    """The PDF cannot be checked safely, so a person must look at it."""


def read_document(pdf: bytes) -> Document:
    try:
        return _read(pdf)
    except UnreadableDocument:
        raise
    except Exception as error:
        # PDF parsers fail in many ways on damaged or hostile files. All of them mean the same here.
        reason = str(error) or type(error).__name__
        raise UnreadableDocument(f"cannot open the PDF: {reason}") from error


def _read(pdf: bytes) -> Document:
    images: list[bytes] = []
    visible: list[str] = []
    hidden: list[HiddenWord] = []
    with pdfplumber.open(io.BytesIO(pdf)) as text_reader, pypdfium2.PdfDocument(pdf) as drawing:
        if not 1 <= len(drawing) <= MAX_PAGES:
            raise UnreadableDocument(f"{len(drawing)} pages, expected 1 to {MAX_PAGES}")
        for index, page in enumerate(text_reader.pages):
            if max(page.width, page.height) > MAX_SIDE:
                raise UnreadableDocument(f"page {index + 1} is larger than {MAX_SIDE} points")
            picture = drawing[index].render(scale=CHECK_SCALE).to_pil().convert("L")
            _require_same_geometry(page, picture)
            for word in page.extract_words(extra_attrs=["size"]):
                reason = _hiding_reason(word, page, picture)
                if reason:
                    hidden.append(HiddenWord(word["text"], reason, index + 1))
                else:
                    visible.append(word["text"])
            images.append(_png(drawing[index].render(scale=MODEL_SCALE).to_pil()))
    if not visible:
        raise UnreadableDocument("no visible text layer (a scan?), so values cannot be checked")
    return Document(tuple(images), " ".join(visible), tuple(hidden))


def _require_same_geometry(page: pdfplumber.page.Page, picture: Image.Image) -> None:
    """A cropped or rotated page moves the picture under the text, so the ink check would lie."""
    expected = (page.width * CHECK_SCALE, page.height * CHECK_SCALE)
    aligned = all(abs(a - b) <= 2 for a, b in zip(picture.size, expected, strict=True))
    if page.rotation or not aligned:
        raise UnreadableDocument("cropped or rotated page")


def _hiding_reason(
    word: dict[str, object], page: pdfplumber.page.Page, picture: Image.Image
) -> HidingReason | None:
    """If the file says there is a word here, the picture must have ink here."""
    x0, top, x1, bottom, size = (
        float(str(word[key])) for key in ("x0", "top", "x1", "bottom", "size")
    )
    if x0 < 0 or top < 0 or x1 > page.width or bottom > page.height:
        return HidingReason.OFF_PAGE
    if size < MIN_FONT_SIZE:
        return HidingReason.TINY
    box = tuple(int(edge * CHECK_SCALE) for edge in (x0, top, x1, bottom))
    shades = picture.crop((box[0], box[1], box[2], box[3])).tobytes()  # one byte per pixel
    has_ink = bool(shades) and max(shades) - min(shades) >= MIN_CONTRAST
    return None if has_ink else HidingReason.NO_INK


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
