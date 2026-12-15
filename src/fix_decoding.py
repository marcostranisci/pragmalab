"""Repair replies that vLLM decoded into the tokenizer's raw byte-level symbols, and find replies that cannot be repaired.

Mistral Small 24B (2501) loaded with its Hugging Face tokenizer decoded the generated tokens without the byte-level
decoder: a space came out as "Ġ", a line break as "Ċ", other bytes as other symbols ("To determine" ->
"ToĠdetermine"). That text is fully recoverable: each symbol stands for one byte (the GPT-2 byte-to-unicode table).
When the symbols were dropped instead ("No.Thisisacomment"), the spaces are lost: those replies must be generated
again (lumi/config_lumi.yml now loads Mistral Small with tokenizer_mode: mistral).

    # repair the response columns of generation CSVs in place (the original is kept as <file>.orig):
    python src/fix_decoding.py $OUT/first_replies/mistral_small_24b_first.csv
    # only report, change nothing:
    python src/fix_decoding.py --check $OUT/first_replies/*.csv $OUT/follow_up/*.csv

Follow-up replies generated after a garbled first reply had the garbled text in their conversation: repairing their
text does not undo that, so regenerate the follow-ups of a model whose first replies needed repair.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path


def _bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 / byte-level BPE table: byte -> printable character."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


_BYTE_OF = {c: b for b, c in _bytes_to_unicode().items()}
_MARKERS = ("Ġ", "Ċ")


def is_bytelevel(text: str) -> bool:
    """True if text looks like undecoded byte-level tokens: 'Ġ' between words, few real spaces."""
    if not isinstance(text, str) or not text:
        return False
    marks = sum(text.count(m) for m in _MARKERS)
    return marks >= 3 and marks > 2 * text.count(" ")


def decode_bytelevel(text: str) -> str:
    """'ToĠdetermineĊ' -> 'To determine\\n'. Characters outside the table are kept as they are."""
    out, buf = [], bytearray()
    for ch in text:
        b = _BYTE_OF.get(ch)
        if b is None:
            if buf:
                out.append(buf.decode("utf-8", errors="replace"))
                buf = bytearray()
            out.append(ch)
        else:
            buf.append(b)
    if buf:
        out.append(buf.decode("utf-8", errors="replace"))
    return "".join(out)


def repair(text: str) -> str:
    return decode_bytelevel(text) if is_bytelevel(text) else text


def is_spaceless(text: str, min_len: int = 80) -> bool:
    """True if a long reply has (almost) no spaces: words glued together, not repairable."""
    if not isinstance(text, str) or len(text) < min_len:
        return False
    letters = len(re.findall(r"[^\W\d_]", text))
    return letters > 0.6 * len(text) and text.count(" ") < len(text) / 40


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--check", action="store_true", help="only report")
    a = ap.parse_args()
    import pandas as pd

    bad_any = False
    for f in map(Path, a.files):
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        changed = False
        for c in [c for c in d.columns if c.endswith("_response")]:
            fixable = d[c].map(is_bytelevel)
            spaceless = d[c].map(is_spaceless) & ~fixable
            if fixable.any() or spaceless.any():
                bad_any = True
                print(f"{f.name} [{c}]: {fixable.sum()} of {len(d)} byte-level (repairable), "
                      f"{spaceless.sum()} without spaces (not repairable: regenerate)")
            if fixable.any() and not a.check:
                d[c] = d[c].map(repair)
                changed = True
        if changed:
            orig = f.with_name(f.name + ".orig")
            if not orig.exists():
                shutil.copy2(f, orig)
            d.to_csv(f, index=False)
            print(f"  repaired -> {f} (original kept: {orig.name})")
    if not bad_any:
        print("no byte-level or space-less replies found")
    return 1 if bad_any and a.check else 0


if __name__ == "__main__":
    sys.exit(main())
