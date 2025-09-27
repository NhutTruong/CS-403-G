import re, emoji
from html import unescape

ABBREV = {"dx": "được", "dc": "được", "dt": "điện thoại"}
EMOTICONS = {":(": "buồn", ":)": "vui"}

PUNCT_RE = re.compile(r"[^\w\sÀ-ỹ]")

def normalize_emoticons(text):
    for k, v in EMOTICONS.items():
        text = text.replace(k, f" {v} ")
    text = emoji.replace_emoji(text, replace=" ")
    return text

def expand_abbrev(text):
    return " ".join(ABBREV.get(w.lower(), w) for w in text.split())

class VietnameseNormalizer:
    def __init__(self, lowercase=True, normalize_unicode=True, strip_html=True,
                 collapse_whitespace=True, expand_abbrev=True, normalize_emojis=True,
                 keep_punct=True):
        self.lowercase = lowercase
        self.normalize_unicode = normalize_unicode
        self.strip_html = strip_html
        self.collapse_whitespace = collapse_whitespace
        self.expand_abbrev_flag = expand_abbrev
        self.normalize_emojis_flag = normalize_emojis
        self.keep_punct = keep_punct

    def __call__(self, text):
        if self.strip_html:
            text = re.sub(r"<[^>]+>", " ", unescape(text))
        if self.lowercase:
            text = text.lower()
        if self.normalize_emojis_flag:
            text = normalize_emoticons(text)
        if self.expand_abbrev_flag:
            text = expand_abbrev(text)
        if not self.keep_punct:
            text = PUNCT_RE.sub(" ", text)
        if self.collapse_whitespace:
            text = re.sub(r"\s+", " ", text).strip()
        return text
