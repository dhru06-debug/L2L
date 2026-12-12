import cv2
import numpy as np
from PIL import Image


class ImagePreprocessor:
    """Cleans a manuscript scan for Tesseract: grayscale -> upscale -> denoise
    -> illumination flatten -> deskew -> binarize (black text on white)."""

    def __init__(self, target_min_width=1600):
        self.target_min_width = target_min_width

    def preprocess(self, image) -> np.ndarray:
        img = self._to_gray(image)
        img = self._upscale(img)
        img = cv2.fastNlMeansDenoising(img, None, h=12, templateWindowSize=7, searchWindowSize=21)
        img = self._flatten_background(img)
        img = self._deskew(img)
        img = self._binarize(img)
        return img

    @staticmethod
    def _to_gray(image) -> np.ndarray:
        if isinstance(image, Image.Image):
            image = image.convert("RGB")
            arr = np.array(image)
        else:
            arr = np.asarray(image)
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        return arr.astype(np.uint8)

    def _upscale(self, img):
        h, w = img.shape
        if w < self.target_min_width:
            s = self.target_min_width / w
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_CUBIC)
        return img

    @staticmethod
    def _flatten_background(img):
        # Removes yellowing / uneven lighting common in palm-leaf & paper scans
        bg = cv2.medianBlur(cv2.dilate(img, np.ones((15, 15), np.uint8)), 21)
        diff = 255 - cv2.absdiff(img, bg)
        return cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)

    @staticmethod
    def _deskew(img):
        inv = cv2.bitwise_not(img)
        _, bw = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        coords = cv2.findNonZero(bw)
        if coords is None:
            return img
        angle = cv2.minAreaRect(coords)[-1]
        angle = -(90 + angle) if angle < -45 else -angle
        if abs(angle) < 0.3 or abs(angle) > 15:  # skip noise / implausible values
            return img
        h, w = img.shape
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def _binarize(img):
        bw = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 31, 15)
        # Guarantee dark text on light background
        if np.mean(bw) < 127:
            bw = cv2.bitwise_not(bw)
        return bw
