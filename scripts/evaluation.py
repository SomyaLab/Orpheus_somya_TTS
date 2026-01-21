#!/usr/bin/env python3
"""
Orpheus Unified Evaluation Suite
--------------------------------
Benchmarks both TTS and Voice Cloning performance.
Integrates:
1. OrpheusEngine (from unified_inference.py)
2. Hybrid ASR (Faster-Whisper for EN, Indic-Conformer for others)
3. Performance (RTF, Memory, Latency, FLOPS) & Quality (WER, CER) Metrics
"""

import os
import re
import sys
import time
import json
import unicodedata
import torch
import numpy as np
import soundfile as sf
import torchaudio
import librosa
from datetime import datetime
from typing import List, Dict, Optional, Any
from jiwer import wer, cer
from transformers import AutoModel
from inference_v2 import OrpheusEngine
from faster_whisper import WhisperModel

from text_normlisation import Transliterator
transliterator = Transliterator()

def normalize_text(text):
    return transliterator.process_text(text)

# --- CONFIGURATION ---
ASR_INDIC_ID = "ai4bharat/indic-conformer-600m-multilingual"
ASR_WHISPER_ID = "large-v3"
SAMPLE_RATE = 16000

def get_test_cases() -> Dict[str, List[Any]]:
    """
    Returns dict(lang: list of {"text": ..., ...}) for multiple test cases per language.
    """
    val_path = os.path.join("data", "val.json")
    if not os.path.exists(val_path):
        raise FileNotFoundError(f"{val_path} does not exist.")
    with open(val_path, "r", encoding="utf-8") as f:
        cases = json.load(f)
    test_cases = dict()
    for item in cases:
        text = item.get("text")
        lang = text[1:3]
        if lang and text:
            lang = lang.upper()
            if lang not in test_cases:
                test_cases[lang] = []
            test_cases[lang].append(item)
    return test_cases

def get_clone_cases() -> Dict[str, List[Any]]:
    """
    Returns dict(lang: list of {"ref_audio": ..., "text": ..., "lang": ..., "ref_duration": ...})
    To extend clone evaluation to multiple test cases per language,
    expects a file 'data/clone_cases.json' (if exists), else uses default single example.
    """
    clone_cases_path = os.path.join("data", "clone_cases.json")
    if os.path.exists(clone_cases_path):
        with open(clone_cases_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        grouped = dict()
        for item in data:
            lang = item.get("lang", "").upper()
            if lang:
                grouped.setdefault(lang, []).append(item)
        return grouped
    else:
        # fallback default
        return {
            "EN": [
                {
                    "ref_audio": "pooja.wav",
                    "text": "We welcome you to Somya Lab, a place of innovation.",
                    "lang": "EN",
                    "ref_duration": 4.0
                }
            ]
        }

def get_10_percent_test_cases() -> Dict[str, List[Any]]:
    """
    Returns dict(lang: list of {"text": ..., ...}) for 10% of the test cases per language.
    """
    test_cases = get_test_cases()
    for lang, cases in test_cases.items():
        test_cases[lang] = cases[:len(cases)//100]
    return test_cases

TTS_TEST_CASES = get_10_percent_test_cases()
CLONE_TEST_CASES = get_clone_cases()
# Dict[lang] = [case1, case2, ...]

def text_normalization(text):
    """
    Perform standard text normalization for TTS.
    This includes:
    - Lowercasing (optional for TTS, depending on language; here we do it)
    - Removing multiple spaces
    - Trim leading/trailing spaces
    - Remove non-printable/control characters
    - Replace common unicode punctuation with ascii equivalents
    """
    # Normalize unicode
    text = unicodedata.normalize("NFKC", text)

    # Lowercase
    text = text.lower()

    # Remove control characters
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C")

    # Replace unicode punctuation with ASCII equivalents
    punct_map = {
        "“": "\"", "”": "\"", "‘": "'", "’": "'",
        "–": "-", "—": "-", "…": "...",
        "´": "'", "`": "'"
    }
    for uni_ch, ascii_ch in punct_map.items():
        text = text.replace(uni_ch, ascii_ch)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    # Strip leading/trailing spaces
    text = text.strip()

    return text

# --- ASR ENGINE ---
class HybridASR:
    """
    Hybrid ASR Engine:
    - Uses Faster-Whisper for English
    - Uses AI4Bharat Conformer for Indic Languages
    """
    def __init__(self, device="cuda"):
        print(f"\n[ASR] Initializing Hybrid ASR on {device}...")
        self.device = device
        self.indic_model = None
        self.whisper_model = None

        # 1. Load Faster Whisper
        self.whisper_model = WhisperModel(ASR_WHISPER_ID, device=device, compute_type="float16")
        print("      ✓ Faster-Whisper (EN) loaded")
        # 2. Load Indic Conformer
        self.indic_model = AutoModel.from_pretrained(ASR_INDIC_ID, trust_remote_code=True).to(device)
        self.indic_model.eval()
        print("      ✓ Indic-Conformer loaded")

    def transcribe(self, audio_path: str, language: str) -> str:
        """Transcribes audio based on language strategy."""
        try:
            # Pre-processing (Load & Resample)
            if language.upper() == "EN":
                if not self.whisper_model: return ""
                segments, _ = self.whisper_model.transcribe(audio_path, beam_size=5)
                text = "".join([s.text for s in segments])
                return text.strip()
            else:
                if not self.indic_model: return ""
                audio, sr = torchaudio.load(audio_path)
                if sr != 16000:
                    resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)
                    audio = resampler(audio)
                if audio.shape[0] > 1:
                    audio = torch.mean(audio, dim=0, keepdim=True)
                audio = audio.to(self.device)
                with torch.no_grad():
                    if language in ["BH", "CH", "MA", "MG"]:
                        language = "HI"
                    transcription = self.indic_model(audio, language.lower(), "rnnt")
                return transcription[0] if isinstance(transcription, list) else transcription
        except Exception as e:
            print(f"      ✗ Transcription Error ({language}): {e}")
            return ""

def safe_mean(values):
    vals = [v for v in values if v is not None]
    return float(np.mean(vals)) if vals else 0.0

# --- EVALUATION ENGINE ---
class Evaluator:
    def __init__(
        self,
        model_path: str,
        adapter_path: Optional[str] = None,
        output_dir="eval_results",
        mode: str = None,
        tts_eval: bool = True,
        clone_eval: bool = True,
    ):
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.mode = mode
        self.output_dir = output_dir
        self.audio_dir = os.path.join(output_dir, "audio")
        os.makedirs(self.audio_dir, exist_ok=True)
        self.asr = HybridASR()
        self.results = []
        self.tts_eval = tts_eval
        self.clone_eval = clone_eval

    def _measure_rtf(self, start_time: float, audio_path: str) -> float:
        inference_time = time.time() - start_time
        try:
            y, sr = sf.read(audio_path)
            duration = len(y) / sr
            return inference_time / duration if duration > 0 else 0
        except:
            return 0

    def _calc_error(self, ref: str, hyp: str):
        if not hyp:
            return 1.0, 1.0
        r = ref.lower().strip()
        h = hyp.lower().strip()
        import re
        r = re.sub(r'[^\w\s]', '', r)
        h = re.sub(r'[^\w\s]', '', h)
        return wer(r, h), cer(r, h)
    
    @staticmethod
    def norm(text):
        import re
        text = re.sub(r'[^\w\s]', '', text)
        return text

    def run_benchmark(self, repetitions=1):
        # --- 1. TTS EVALUATION ---
        if self.tts_eval and (self.mode is None or self.mode == "tts"):
            self.engine = OrpheusEngine(
                model_path=self.model_path,
                adapter_path=self.adapter_path,
                device="cuda" if torch.cuda.is_available() else "cpu",
                mode="tts"
            )
            print(f"\n{'='*60}\nSTARTING BENCHMARK (Reps: {repetitions}, Mode: TTS)\n{'='*60}")
            print("\n[Phase 1] Evaluating Text-to-Speech...")
            for lang, item_list in TTS_TEST_CASES.items():
                lang_metrics = {'rtf': [], 'wer': [], 'cer': []}
                for idx, item in enumerate(item_list):
                    text = item.get("text", "")
                    file_tag = f"{lang}_{idx}"
                    filename = f"tts_{file_tag}.wav"
                    out_path = os.path.join(self.audio_dir, filename)
                    for i in range(repetitions):
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        start = time.time()
                        self.engine.run_tts(normalize_text(text[5:]), out_path, language=lang, speaker="F")
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        rtf = self._measure_rtf(start, out_path)
                        if i == 0:  # only ASR, WER, CER for first rep
                            hyp = self.asr.transcribe(out_path, lang)
                            text = self.norm(text)
                            w, c = self._calc_error(text, hyp)
                            print(f"  ► {lang} [{idx}] - RTF: {rtf:.3f} | WER: {w:.2f} | CER: {c:.2f} | Hyp: {hyp}")
                            lang_metrics['wer'].append(w)
                            lang_metrics['cer'].append(c)
                        lang_metrics['rtf'].append(rtf)
                # Multi-examples: average over all examples per language
                self._log_result("tts", lang, f"{len(item_list)} prompt(s)", lang_metrics)

        # --- 2. CLONING EVALUATION ---
        if self.clone_eval and (self.mode is None or self.mode == "clone"):
            self.engine = OrpheusEngine(
                model_path=self.model_path,
                adapter_path=self.adapter_path,
                device="cuda" if torch.cuda.is_available() else "cpu",
                mode="clone"
            )
            print(f"\n{'='*60}\nSTARTING BENCHMARK (Reps: {repetitions}, Mode: CLONE)\n{'='*60}")
            print("\n[Phase 2] Evaluating Voice Cloning\n")
            for lang, case_list in CLONE_TEST_CASES.items():
                lang_metrics = {'rtf': [], 'wer': [], 'cer': []}
                for idx, case in enumerate(case_list):
                    ref = case['ref_audio']
                    if not os.path.exists(ref):
                        print(f"  ⚠ Skipping {ref}: File not found.")
                        continue
                    text = case['text']
                    file_tag = f"{lang}_{idx}"
                    filename = f"clone_{file_tag}_{os.path.basename(ref)}"
                    out_path = os.path.join(self.audio_dir, filename)
                    for i in range(repetitions):
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        start = time.time()
                        self.engine.run_clone(
                            ref_audio=ref,
                            text=text,
                            output_path=out_path,
                            ref_duration=case.get('ref_duration', 4.0)
                        )
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        rtf = self._measure_rtf(start, out_path)
                        if i == 0:
                            hyp = self.asr.transcribe(out_path, lang)
                            w, c = self._calc_error(text, hyp)
                            print(f"  ► {lang} [{idx}] - (Clone) RTF: {rtf:.3f} | WER: {w:.2f} | CER: {c:.2f} | Hyp: {hyp}")
                            lang_metrics['wer'].append(w)
                            lang_metrics['cer'].append(c)
                        lang_metrics['rtf'].append(rtf)
                self._log_result("clone", lang, f"{len(case_list)} prompt(s)", lang_metrics)
        self._generate_report()

    def _log_result(self, mode, lang, text, metrics):
        # Aggregate: mean over all example-level (for per-language aggregate)
        self.results.append({
            'mode': mode,
            'lang': lang,
            'text': text,
            'avg_rtf': safe_mean(metrics['rtf']),
            'avg_wer': safe_mean(metrics['wer']) if metrics['wer'] else 0.0,
            'avg_cer': safe_mean(metrics['cer']) if metrics['cer'] else 0.0
        })

    def _generate_report(self):
        report_path = os.path.join(self.output_dir, f"final_report_{self.mode or 'all'}.md")
        json_path = os.path.join(self.output_dir, f"metrics_{self.mode or 'all'}.json")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(f"# Orpheus Evaluation Report\n")
            f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
            has_tts = any(r['mode'] == 'tts' for r in self.results)
            has_clone = any(r['mode'] == 'clone' for r in self.results)

            f.write("## 1. Executive Summary\n")
            if has_tts:
                avg_tts_rtf = safe_mean([r['avg_rtf'] for r in self.results if r['mode'] == 'tts'])
                f.write(f"- **TTS Speed:** {avg_tts_rtf:.3f} RTF\n")
            if has_clone:
                avg_clone_rtf = safe_mean([r['avg_rtf'] for r in self.results if r['mode'] == 'clone'])
                if not np.isnan(avg_clone_rtf):
                    f.write(f"- **Cloning Speed:** {avg_clone_rtf:.3f} RTF\n")
            f.write("\n")

            f.write("## 2. Detailed Metrics (aggregated per language)\n")
            f.write("| Mode | Lang | #Cases | RTF | WER | CER | Prompt_info |\n")
            f.write("|---|---|---|---|---|---|---|\n")
            for r in self.results:
                case_num = r['text'].split()[0] if r['text'].endswith("prompt(s)") else "?"
                f.write(f"| {r['mode']} | {r['lang']} | {case_num} | {r['avg_rtf']:.3f} | {r['avg_wer']:.3f} | {r['avg_cer']:.3f} | {r['text']} |\n")
        with open(json_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"\n{'='*60}")
        print(f"✓ Evaluation Complete.")
        print(f"  Report: {report_path}")
        print(f"  Audio:  {self.audio_dir}")

if __name__ == "__main__":
    # === USER CONFIG ===
    MODEL_PATH = "models/orpheus_multilingual_extended_merged"
    ADAPTER_PATH = None # "models/zero_shot_adapter_v2/final_model"
    # Optional toggling via envvars/arguments; fallback default is both evals enabled
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="tts", choices=["tts", "clone", "all"])
    parser.add_argument("--disable-tts", action="store_true", help="Disable TTS evaluation")
    parser.add_argument("--disable-clone", action="store_true", help="Disable Clone evaluation")
    parser.add_argument("--repetitions", type=int, default=1, help="Repetitions per sample")
    args = parser.parse_args()

    if not os.path.exists(MODEL_PATH):
        print(f"⚠ Model path not found: {MODEL_PATH}")
        # Proceeding anyway assuming user might have mounted it differently

    tts_eval = not args.disable_tts
    clone_eval = not args.disable_clone
    run_mode = None if (args.mode is None or args.mode == "all") else args.mode

    evaluator = Evaluator(MODEL_PATH, ADAPTER_PATH, mode=run_mode, tts_eval=tts_eval, clone_eval=clone_eval)
    evaluator.run_benchmark(repetitions=args.repetitions)