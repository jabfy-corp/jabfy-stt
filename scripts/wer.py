"""WER measurement harness (Performance > WER protocol).

Usage: record WAVs named per tests/data/phrases.json in tests/data/, then:

    python scripts/wer.py --model base
    python scripts/wer.py --model small

Prints per-phrase WER and the corpus average for the results table in
jabfy-docs/documentation/performance/stt-wer.md.
"""

import argparse
import json
import re
import unicodedata
import wave
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "tests" / "data"


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^\w\s]", "", text).strip()


def wav_to_pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(f"{path}: expected mono 16-bit WAV")
        return wf.readframes(wf.getnframes())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="base")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    args = parser.parse_args()

    import jiwer
    from sttd.engine import FasterWhisperEngine

    manifest = json.loads((DATA_DIR / "phrases.json").read_text(encoding="utf-8"))
    engine = FasterWhisperEngine(args.model, "fr", args.device, args.compute_type)

    wers = []
    for wav_name, reference in manifest["phrases"].items():
        wav_path = DATA_DIR / wav_name
        if not wav_path.exists():
            print(f"skip {wav_name}: not recorded yet")
            continue
        hypothesis = engine.transcribe(wav_to_pcm(wav_path)).text
        ref, hyp = normalize(reference), normalize(hypothesis)
        wer = jiwer.wer(ref, hyp)
        wers.append(wer)
        print(f"{wav_name}: WER={wer:.1%}\n  ref: {ref}\n  hyp: {hyp}")

    if wers:
        print(f"\nCorpus WER ({len(wers)} phrases): {sum(wers)/len(wers):.1%}")
    else:
        print("No recordings found. Record the WAVs listed in phrases.json first.")


if __name__ == "__main__":
    main()
