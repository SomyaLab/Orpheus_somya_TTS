"""
Unified Transliteration & Normalization Module for Indic TTS

This module provides:
- Pre-processing (Acronyms, Currency, Symbols)
- Language detection for Indic scripts
- Smart Parsing (Separating Numbers, English, and Indic text)
- Transliteration of numbers to Indic words
- Transliteration of English words to Indic script (Hinglish support)
"""

import re
import unicodedata
from typing import List, Dict, Optional, Any
from num_to_words import num_to_word
from indic_transliteration import sanscript

class IndicLanguageDetector:
    """Detects Indic languages based on Unicode ranges."""
    
    # Map Unicode ranges to ISO language codes
    # Expanded to cover major Indic scripts
    SCRIPT_RANGES = {
        (0x0000, 0x007F): ['en'],        # English
        (0x0900, 0x097F): ['hi', 'mr', 'sa'],  # Devanagari (Hindi, Marathi, Sanskrit)
        (0x0980, 0x09FF): ['bn'],        # Bengali
        (0x0A80, 0x0AFF): ['gu'],        # Gujarati
        (0x0B00, 0x0B7F): ['or'],        # Oriya
        (0x0B80, 0x0BFF): ['ta'],        # Tamil
        (0x0C00, 0x0C7F): ['te'],        # Telugu
        (0x0C80, 0x0CFF): ['kn'],        # Kannada
    }
    
    # Sanscript Scheme Mapping
    SCHEME_MAP = {
        'hi': sanscript.DEVANAGARI, 'mr': sanscript.DEVANAGARI, 'sa': sanscript.DEVANAGARI,
        'bn': sanscript.BENGALI, 'gu': sanscript.GUJARATI,
        'ta': sanscript.TAMIL, 'te': sanscript.TELUGU, 'kn': sanscript.KANNADA,
    }

    @staticmethod
    def detect_script(text: str) -> Optional[str]:
        """Detect the primary script in the text."""
        script_counts = {}
        for char in text:
            code_point = ord(char)
            for (start, end), langs in IndicLanguageDetector.SCRIPT_RANGES.items():
                if start <= code_point <= end:
                    lang = langs[0]
                    script_counts[lang] = script_counts.get(lang, 0) + 1
                    break
        
        if not script_counts: return 'en'
        return max(script_counts.items(), key=lambda x: x[1])[0]
    
    @staticmethod
    def get_sanscript_scheme(lang_code: str):
        return IndicLanguageDetector.SCHEME_MAP.get(lang_code, sanscript.DEVANAGARI)


class TextNormalizer:
    """Handles Pre-processing: Acronyms, Currency, Symbols."""
    
    def __init__(self):
        # Matches 2+ Uppercase letters (US, NASA)
        self.acronym_pattern = re.compile(r'\b([A-Z][A-Z0-9&]{1,})\b')
        # Matches Currency ($50, ₹100)
        self.currency_pattern = re.compile(r'([$£€₹])\s?(\d+(?:\.\d+)?)')
        
        self.symbols = {
            "en": {"%": "percent", "&": "and", "+": "plus", "=": "equals", "@": "at", "/": "slash"},
            "hi": {"%": "pratishat", "&": "aur", "+": "jama", "=": "barabar", "@": "at", "/": "bata"}
            # Add other languages as needed, fallback to 'en'
        }
        
        self.currency_names = {
            "$": {"en": "dollar", "hi": "dollar"},
            "€": {"en": "euro", "hi": "euro"},
            "£": {"en": "pound", "hi": "pound"},
            "₹": {"en": "rupee", "hi": "rupaye"},
        }

    def _expand_currency(self, match, lang='en'):
        symbol, amount = match.groups()
        try:
            val = float(amount) if '.' in amount else int(amount)
            # We convert number to words HERE so it becomes part of the text stream
            num_str = num_to_word(val, lang=lang)
        except:
            num_str = amount
            
        c_lang = lang if lang in self.currency_names['$'] else 'en'
        currency_name = self.currency_names.get(symbol, {}).get(c_lang, "currency")
        
        if c_lang == 'en' and (float(amount) > 1): currency_name += "s"
        return f"{num_str} {currency_name}"

    def normalize(self, text: str, lang: str = 'en') -> str:
        """
        Applies cleaning rules before parsing.
        1. Acronyms (US -> U S)
        2. Currency ($5 -> five dollars)
        3. Symbols (% -> percent)
        """
        # 1. Acronyms
        text = self.acronym_pattern.sub(lambda x: " ".join(x.group(0)), text)
        
        # 2. Currency
        # Note: We use the 'lang' to determine how to read the money
        text = self.currency_pattern.sub(lambda x: self._expand_currency(x, lang), text)
        
        # 3. Symbols
        sym_map = self.symbols.get(lang, self.symbols['en'])
        for sym, word in sym_map.items():
            text = text.replace(sym, f" {word} ")
            
        return text


class Transliterator:
    """Main Class: Normalizes text and Transliterates Numbers/English."""
    
    def __init__(self, default_lang: str = 'hi'):
        self.default_lang = default_lang
        self.detector = IndicLanguageDetector()
        self.normalizer = TextNormalizer()
        
        # Regex for Parsing
        self.number_pattern = re.compile(r'-?\d+(?:\.\d+)?')
        self.english_pattern = re.compile(r'\b[a-zA-Z]+\b')

    def transliterate_number(self, number_str: str, lang: str) -> str:
        """Robust number to word conversion."""
        try:
            val = float(number_str) if '.' in number_str else int(number_str)
            return num_to_word(val, lang=lang)
        except (NotImplementedError, ImportError):
            # Fallback for unsupported languages in num2words
            return number_str 
        except Exception:
            return number_str

    def transliterate_english_word(self, word: str, lang: str) -> Optional[str]:
        """Transliterates English word to Indic script (e.g. Hello -> हेलो)."""
        try:
            target_script = self.detector.get_sanscript_scheme(lang)
            # ITRANS is a phonetic scheme, good for approx English mapping
            return sanscript.transliterate(word.lower(), sanscript.ITRANS, target_script)
        except:
            return None

    def process_text(self, text: str, lang: Optional[str] = None, 
                     transliterate_numbers: bool = True,
                     transliterate_english: bool = False) -> str:
        
        # 1. Detect Language & Normalize Hygiene
        if lang is None:
            lang = self.detector.detect_script(text)
        
        # 2. Pre-processing (Acronyms, Currency, Symbols)
        # This converts "$50" -> "fifty dollars" (or indic equivalent)
        text = self.normalizer.normalize(text, lang)
        
        # 3. Parsing & Segmentation
        # We parse the text to identify what is still a Number or English word
        segments = []
        last_pos = 0
        
        # Find matches (Numbers & English)
        matches = []
        if transliterate_numbers:
            for m in self.number_pattern.finditer(text):
                matches.append({'type': 'number', 'obj': m})
        
        if transliterate_english:
            for m in self.english_pattern.finditer(text):
                # Skip if it's actually part of an acronym we spaced out (single letters)
                if len(m.group()) > 1: 
                    matches.append({'type': 'english', 'obj': m})
        
        matches.sort(key=lambda x: x['obj'].start())
        
        # 4. Reconstruction with Transliteration
        result = []
        for match in matches:
            m = match['obj']
            # Add text before match
            if m.start() > last_pos:
                result.append(text[last_pos:m.start()])
            
            content = m.group()
            replacement = content
            
            if match['type'] == 'number':
                replacement = self.transliterate_number(content, lang)
            elif match['type'] == 'english':
                trans = self.transliterate_english_word(content, lang)
                if trans: replacement = trans
            
            result.append(str(replacement))
            last_pos = m.end()
        
        # Add remaining text
        if last_pos < len(text):
            result.append(text[last_pos:])
            
        # Join and clean extra whitespace
        final_text = "".join(result)
        return re.sub(r'\s+', ' ', final_text).strip()

if __name__ == "__main__":
    # Initialize
    # 'kn' (Kannada) as default for testing
    ts = Transliterator(default_lang='kn')
    
    print(f"{'='*20} TESTING {'='*20}\n")

    # Case 1: Complex Mixed Content (Kannada)
    # Includes: English Word, Number, Symbol, Acronym
    txt1 = "ISRO launch madida rocket 100% success aagide."
    print(f"Input:  {txt1}")
    # We allow English transliteration to turn 'rocket' -> 'राकेट' (in Kannada script)
    res1 = ts.process_text(txt1, lang='kn', transliterate_english=True)
    print(f"Output: {res1}\n")
    # Expected: "I S R O launch madida [rocket_in_kannada] [100_in_kannada] [percent_in_kannada] success aagide."

    # Case 2: Currency and Hindi
    txt2 = "Iska price ₹500 hai."
    print(f"Input:  {txt2}")
    res2 = ts.process_text(txt2, lang='hi', transliterate_english=True)
    print(f"Output: {res2}\n")
    # Expected: "Iska price paanch sau rupaye hai."

    # Case 3: English (Standard Norm)
    txt3 = "The US economy grew by 2.5%."
    print(f"Input:  {txt3}")
    res3 = ts.process_text(txt3, lang='en')
    print(f"Output: {res3}\n")
    # Expected: "The U S economy grew by two point five percent."