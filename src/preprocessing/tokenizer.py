from underthesea import word_tokenize

class VietnameseTokenizer:
    def __init__(self, enable=True):
        self.enable = enable

    def __call__(self, text):
        if not self.enable:
            return text
        return " ".join(word_tokenize(text, format="text").split())
