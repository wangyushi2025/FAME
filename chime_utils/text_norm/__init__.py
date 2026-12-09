"""CHiME8 entry point used by meeteval. Other CHiME normalizers are not bundled."""
from .whisper_like import EnglishTextNormalizer


def get_txt_norm(txt_norm):
    if txt_norm != "chime8":
        raise ValueError("The bundled text normalizer supports chime8 only")
    return EnglishTextNormalizer()
