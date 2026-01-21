"""
Orpheus Text Processing

Unified text normalization and transliteration for Indic TTS.

Handles:
- Acronym expansion (US -> U S)
- Currency conversion (₹500 -> paanch sau rupaye)
- Symbol replacement (% -> percent)
- Number to words conversion
- English to Indic script transliteration (optional)
"""

import re
import unicodedata
from typing import Optional
from num_to_words import num_to_word
from indic_transliteration import sanscript


class IndicLanguageDetector:
    """Detects Indic languages based on Unicode character ranges."""
    
    # Unicode ranges for different scripts
    SCRIPT_RANGES = {
        (0x0000, 0x007F): ["en"],           # ASCII/English
        (0x0900, 0x097F): ["hi", "mr", "sa"],  # Devanagari
        (0x0980, 0x09FF): ["bn"],           # Bengali
        (0x0A80, 0x0AFF): ["gu"],           # Gujarati
        (0x0B00, 0x0B7F): ["or"],           # Oriya
        (0x0B80, 0x0BFF): ["ta"],           # Tamil
        (0x0C00, 0x0C7F): ["te"],           # Telugu
        (0x0C80, 0x0CFF): ["kn"],           # Kannada
    }
    
    # Sanscript scheme mapping
    SCHEME_MAP = {
        "hi": sanscript.DEVANAGARI,
        "mr": sanscript.DEVANAGARI,
        "sa": sanscript.DEVANAGARI,
        "bn": sanscript.BENGALI,
        "gu": sanscript.GUJARATI,
        "ta": sanscript.TAMIL,
        "te": sanscript.TELUGU,
        "kn": sanscript.KANNADA,
    }

    @staticmethod
    def detect_script(text: str) -> str:
        """
        Detect the primary script in the text.
        
        Args:
            text: Input text
            
        Returns:
            Language code (e.g., 'hi', 'en', 'kn')
        """
        script_counts = {}
        
        for char in text:
            code_point = ord(char)
            for (start, end), langs in IndicLanguageDetector.SCRIPT_RANGES.items():
                if start <= code_point <= end:
                    lang = langs[0]
                    script_counts[lang] = script_counts.get(lang, 0) + 1
                    break
        
        if not script_counts:
            return "en"
        
        return max(script_counts.items(), key=lambda x: x[1])[0]
    
    @staticmethod
    def get_sanscript_scheme(lang_code: str):
        """Get the sanscript scheme for a language code."""
        return IndicLanguageDetector.SCHEME_MAP.get(
            lang_code, 
            sanscript.DEVANAGARI
        )


class TextNormalizer:
    """Handles text preprocessing: acronyms, currency, symbols."""
    
    def __init__(self):
        # Matches 2+ uppercase letters (US, NASA, etc.)
        self.acronym_pattern = re.compile(r"\b([A-Z][A-Z0-9&]{1,})\b")
        
        # Matches currency ($50, ₹100, etc.)
        self.currency_pattern = re.compile(r"([$£€₹])\s?(\d+(?:\.\d+)?)")
        
        # Symbol mappings by language
        self.symbols = {
            "en": {
                "%": "percent",
                "&": "and",
                "+": "plus",
                "=": "equals",
                "@": "at",
                "/": "slash"
            },
            "hi": {
                "%": "pratishat",
                "&": "aur",
                "+": "jama",
                "=": "barabar",
                "@": "at",
                "/": "bata"
            }
        }
        
        # Currency names by symbol and language
        self.currency_names = {
            "$": {"en": "dollar", "hi": "dollar"},
            "€": {"en": "euro", "hi": "euro"},
            "£": {"en": "pound", "hi": "pound"},
            "₹": {"en": "rupee", "hi": "rupaye"},
        }

    def _expand_currency(self, match, lang: str = "en") -> str:
        """Convert currency to words."""
        symbol, amount = match.groups()
        
        try:
            val = float(amount) if "." in amount else int(amount)
            num_str = num_to_word(val, lang=lang)
        except Exception:
            num_str = amount
        
        c_lang = lang if lang in self.currency_names["$"] else "en"
        currency_name = self.currency_names.get(symbol, {}).get(c_lang, "currency")
        
        # Pluralize for English
        if c_lang == "en" and float(amount) > 1:
            currency_name += "s"
        
        return f"{num_str} {currency_name}"

    def normalize(self, text: str, lang: str = "en") -> str:
        """
        Apply normalization rules.
        
        1. Expand acronyms (US -> U S)
        2. Convert currency ($5 -> five dollars)
        3. Replace symbols (% -> percent)
        
        Args:
            text: Input text
            lang: Language code for localization
            
        Returns:
            Normalized text
        """
        # 1. Acronyms: Add spaces between letters
        text = self.acronym_pattern.sub(lambda x: " ".join(x.group(0)), text)
        
        # 2. Currency: Convert to words
        text = self.currency_pattern.sub(
            lambda x: self._expand_currency(x, lang), 
            text
        )
        
        # 3. Symbols: Replace with words
        sym_map = self.symbols.get(lang, self.symbols["en"])
        for sym, word in sym_map.items():
            text = text.replace(sym, f" {word} ")
        
        return text


class Transliterator:
    """
    Main text processing class.
    
    Combines normalization with optional transliteration of
    numbers and English words to Indic scripts.
    """
    
    def __init__(self, default_lang: str = "hi"):
        self.default_lang = default_lang
        self.detector = IndicLanguageDetector()
        self.normalizer = TextNormalizer()
        
        # Regex patterns
        self.number_pattern = re.compile(r"-?\d+(?:\.\d+)?")
        self.english_pattern = re.compile(r"\b[a-zA-Z]+\b")

    def transliterate_number(self, number_str: str, lang: str) -> str:
        """Convert number string to words in target language."""
        try:
            val = float(number_str) if "." in number_str else int(number_str)
            return num_to_word(val, lang=lang)
        except (NotImplementedError, ImportError, Exception):
            return number_str

    def transliterate_english_word(self, word: str, lang: str) -> Optional[str]:
        """Transliterate English word to Indic script."""
        try:
            target_script = self.detector.get_sanscript_scheme(lang)
            return sanscript.transliterate(
                word.lower(), 
                sanscript.ITRANS, 
                target_script
            )
        except Exception:
            return None

    def process_text(
        self,
        text: str,
        lang: Optional[str] = None,
        transliterate_numbers: bool = True,
        transliterate_english: bool = False
    ) -> str:
        """
        Process text with normalization and optional transliteration.
        
        Args:
            text: Input text
            lang: Target language (auto-detected if None)
            transliterate_numbers: Convert numbers to words
            transliterate_english: Transliterate English to Indic script
            
        Returns:
            Processed text
        """
        # 1. Detect language if not provided
        if lang is None:
            lang = self.detector.detect_script(text)
        
        # 2. Apply normalization (acronyms, currency, symbols)
        text = self.normalizer.normalize(text, lang)
        
        # 3. Find and replace numbers/English words
        matches = []
        
        if transliterate_numbers:
            for m in self.number_pattern.finditer(text):
                matches.append({"type": "number", "obj": m})
        
        if transliterate_english:
            for m in self.english_pattern.finditer(text):
                # Skip single letters (from acronym expansion)
                if len(m.group()) > 1:
                    matches.append({"type": "english", "obj": m})
        
        matches.sort(key=lambda x: x["obj"].start())
        
        # 4. Reconstruct text with replacements
        result = []
        last_pos = 0
        
        for match in matches:
            m = match["obj"]
            
            # Add text before match
            if m.start() > last_pos:
                result.append(text[last_pos:m.start()])
            
            content = m.group()
            replacement = content
            
            if match["type"] == "number":
                replacement = self.transliterate_number(content, lang)
            elif match["type"] == "english":
                trans = self.transliterate_english_word(content, lang)
                if trans:
                    replacement = trans
            
            result.append(str(replacement))
            last_pos = m.end()
        
        # Add remaining text
        if last_pos < len(text):
            result.append(text[last_pos:])
        
        # Clean up whitespace
        final_text = "".join(result)
        return re.sub(r"\s+", " ", final_text).strip()


# =============================================================================
# Convenience Functions
# =============================================================================

_default_transliterator = None


def get_transliterator() -> Transliterator:
    """Get the default transliterator instance."""
    global _default_transliterator
    if _default_transliterator is None:
        _default_transliterator = Transliterator()
    return _default_transliterator


def normalize_text(text: str, lang: Optional[str] = None) -> str:
    """
    Normalize text for TTS.
    
    Args:
        text: Input text
        lang: Optional language code
        
    Returns:
        Normalized text
    """
    return get_transliterator().process_text(text, lang=lang)


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == "__main__":
    ts = Transliterator(default_lang="kn")
    
    print(f"{'='*20} TESTING {'='*20}\n")

    # Test 1: Mixed content
    txt1 = "ISRO launch madida rocket 100% success aagide."
    print(f"Input:  {txt1}")
    res1 = ts.process_text(txt1, lang="kn", transliterate_english=True)
    print(f"Output: {res1}\n")

    # Test 2: Currency and Hindi
    txt2 = "Iska price ₹500 hai."
    print(f"Input:  {txt2}")
    res2 = ts.process_text(txt2, lang="hi", transliterate_english=True)
    print(f"Output: {res2}\n")

    # Test 3: English standard
    txt3 = "The US economy grew by 2.5%."
    print(f"Input:  {txt3}")
    res3 = ts.process_text(txt3, lang="en")
    print(f"Output: {res3}\n")
