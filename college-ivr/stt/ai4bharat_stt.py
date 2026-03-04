"""Compatibility wrapper for legacy imports."""


def ai4bharat_stt(audio_path: str, lang: str = "hi"):
    try:
        from stt.AI4 import ai4bharat_stt as _impl

        return _impl(audio_path, lang=lang)
    except Exception:
        return ""


__all__ = ["ai4bharat_stt"]
