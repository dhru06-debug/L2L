import re

from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

# --- Archaic letters -> modern ------------------------------------------------
CHAR_MAP = {
    "\u0CDE": "\u0CB3",  # ೞ (zha) -> ಳ
    "\u0CB1": "\u0CB0",  # ಱ (rra) -> ರ
    "\u0CF1": "",        # stray jihvamuliya/upadhmaniya artefacts
    "\u0CF2": "",
}

# --- Lexicon: Old (Halegannada) -> Modern Kannada. EXTEND THIS with your corpus.
LEXICON = {
    "ಪೆಸರ್": "ಹೆಸರು", "ಪಾಲ್": "ಹಾಲು", "ಪೊನ್": "ಹೊನ್ನು", "ಪಣ್": "ಹಣ್ಣು",
    "ಪೞೆ": "ಹಳೆ", "ಪೞಯ": "ಹಳೆಯ", "ಪಲ": "ಹಲವು", "ಪೊಸ": "ಹೊಸ", "ಪೊಲ": "ಹೊಲ",
    "ಪುಲ್": "ಹುಲ್ಲು", "ಪಾವು": "ಹಾವು", "ಪಿರಿದು": "ಹಿರಿದು", "ಪೊೞಲ್": "ಹೊಳಲು",
    "ಎೞ್": "ಏಳು", "ಒಂದು": "ಒಂದು", "ಅಂ": "ಅದು",
    "ಆಂ": "ನಾನು", "ಎನ್ನ": "ನನ್ನ", "ನಿನ್ನ": "ನಿನ್ನ", "ತನ್ನ": "ತನ್ನ",
    "ಅರಸಂ": "ಅರಸ", "ಅರಸನ್": "ಅರಸನು", "ಊರ್": "ಊರು", "ನಾಡ್": "ನಾಡು",
    "ಕಾಡ್": "ಕಾಡು", "ಬೀಡ್": "ಬೀಡು", "ನೀರ್": "ನೀರು", "ಕಲ್": "ಕಲ್ಲು",
    "ಮಗನ್": "ಮಗನು", "ಮಗಳ್": "ಮಗಳು", "ಅರ್ಥಂ": "ಅರ್ಥ", "ಧರ್ಮಂ": "ಧರ್ಮ",
    "ಶ್ರೀ": "ಶ್ರೀ", "ಕೆಯ್": "ಕೈ", "ಕಯ್": "ಕೈ", "ಪೊಯ್": "ಹೊಯ್", "ಮೆಯ್": "ಮೈ",
    "ಒಡೆಯಂ": "ಒಡೆಯ", "ತಮ್ಮ": "ತಮ್ಮ", "ಇರ್ದ": "ಇದ್ದ", "ಇರ್ದಂ": "ಇದ್ದನು",
    "ಆದಂ": "ಆದನು", "ಬಂದಂ": "ಬಂದನು", "ಪೋದಂ": "ಹೋದನು", "ಪೋಗು": "ಹೋಗು",
    "ಕೊಟ್ಟಂ": "ಕೊಟ್ಟನು", "ಮಾಡಿದಂ": "ಮಾಡಿದನು", "ಇಟ್ಟಂ": "ಇಟ್ಟನು",
    "ಎಂದು": "ಎಂದು", "ಅದನ್": "ಅದನ್ನು", "ಇದನ್": "ಇದನ್ನು", "ಅವನ್": "ಅವನು",
    "ಇವನ್": "ಇವನು", "ಅವಳ್": "ಅವಳು", "ಅವರ್": "ಅವರು", "ಇವರ್": "ಇವರು",
}

KAN_CONS = [chr(c) for c in range(0x0C95, 0x0CB9 + 1)] + ["\u0CDE"]
VIRAMA = "\u0CCD"
LONG_MARKS = set("ಾೀೂೇೋೈೌೄ")
SHORT_MARKS = set("ಿುೃೆೊ")
DOUBLING = set("ಲಳನಣ")   # final consonants that geminate after a short vowel
KAN_RANGE = re.compile(r"[\u0C80-\u0CFF]")
NOISE = re.compile(r"[^\u0C80-\u0CFF0-9\s.,;:!?\-()'\"।॥]")


class NLPPipeline:
    """Rule + lexicon baseline for Old Kannada (Halegannada) -> Modern Kannada.
    Stages: clean -> normalize (Indic NLP) -> letter map -> lexicon -> ending rules."""

    def __init__(self, lexicon=None):
        self.lexicon = {**LEXICON, **(lexicon or {})}
        self.normalizer = IndicNormalizerFactory().get_normalizer("kn")

    # ---------- public ----------
    def process_text(self, raw_text: str) -> str:
        if not raw_text or not KAN_RANGE.search(raw_text):
            return raw_text or ""
        out_lines = []
        for line in raw_text.splitlines():
            line = self._clean(line)
            out_lines.append(" ".join(self._convert_word(w) for w in line.split()))
        return "\n".join(out_lines).strip()


    def process_with_diff(self, raw_text: str):
        """Same conversion as process_text, but returns per-line lists of
        (old_word, new_word) pairs so the UI can highlight what changed."""
        lines = []
        if not raw_text or not KAN_RANGE.search(raw_text):
            return lines
        for line in raw_text.splitlines():
            line = self._clean(line)
            lines.append([(w, self._convert_word(w)) for w in line.split()])
        return lines

    # ---------- stages ----------
    def _clean(self, line):
        line = NOISE.sub("", line)
        return self.normalizer.normalize(line)

    def _convert_word(self, word):
        core = word.strip(".,;:!?()'\"।॥-")
        if not core or not KAN_RANGE.search(core):
            return word
        # 1. lexicon on the raw form, then on the letter-mapped form
        if core in self.lexicon:
            return word.replace(core, self.lexicon[core])
        mapped = self._map_chars(core)
        if mapped in self.lexicon:
            return word.replace(core, self.lexicon[mapped])
        # 2. morphological ending rules
        mapped = self._ending_rules(mapped)
        return word.replace(core, mapped)

    @staticmethod
    def _map_chars(w):
        for old, new in CHAR_MAP.items():
            w = w.replace(old, new)
        return w

    @staticmethod
    def _ending_rules(w):
        # past 3rd-person masc: -ದಂ -> -ದನು  (ಬಂದಂ -> ಬಂದನು)
        if w.endswith("ದಂ"):
            return w[:-1] + "ನು"
        # old nominative -ಂ on masculine nouns: ಅರಸಂ -> ಅರಸ
        if w.endswith("ಂ") and len(w) > 2:
            return w[:-1]
        # bare final consonant+virama: add -ು, geminate after short vowel
        if len(w) >= 3 and w.endswith(VIRAMA) and w[-2] in KAN_CONS:
            final, prev = w[-2], w[-3]
            if final in DOUBLING and (prev in KAN_CONS or prev in SHORT_MARKS):
                return w[:-2] + final + VIRAMA + final + "ು"
            return w[:-1] + "ು"
        return w
