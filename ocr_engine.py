import os
import shutil

import numpy as np
import pytesseract
from PIL import Image


class OCREngine:
    """Thin Tesseract wrapper. Needs the Tesseract binary + kan.traineddata
    (or a custom Old-Kannada model passed via `lang`, with tessdata_dir)."""

    def __init__(self, lang="kan", psm=6, oem=1, tessdata_dir=None, tesseract_cmd=None):
        self.lang = lang
        self.config = f"--oem {oem} --psm {psm}"
        if tessdata_dir:
            self.config += f' --tessdata-dir "{tessdata_dir}"'
        cmd = tesseract_cmd or os.environ.get("TESSERACT_CMD")
        if cmd:
            pytesseract.pytesseract.tesseract_cmd = cmd
        elif not shutil.which("tesseract"):
            win = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
            if os.path.exists(win):
                pytesseract.pytesseract.tesseract_cmd = win
            else:
                raise RuntimeError(
                    "Tesseract not found. Install it and add to PATH, or set TESSERACT_CMD.")
        self._check_language()

    def _check_language(self):
        available = pytesseract.get_languages(config="")
        missing = [l for l in self.lang.split("+") if l not in available]
        if missing:
            raise RuntimeError(
                f"Tesseract language data missing: {missing}. "
                f"Download {missing[0]}.traineddata into the tessdata folder.")

    def extract_text(self, image) -> str:
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        text = pytesseract.image_to_string(image, lang=self.lang, config=self.config)
        return text.strip()
