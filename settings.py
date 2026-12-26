"""Physical card guard. Call before importing torch or initializing CUDA."""
import os
import subprocess
from pathlib import Path

MODEL = Path(os.environ.get("MOE_MODEL", "models/DeepSeek-V2-Lite")).expanduser()
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n <= 1:\n        return n\n    return",
    "中国的首都是",
    "The following is a list of prime numbers: 2, 3, 5, 7, 11,",
]
PASSAGE = """The library keeps a copy of every recent book in a small reading room.
When a reader asks for a book, the librarian fetches the next volume from
the archive while the reader studies the current one. A second reader
arrives with a question about a different topic. How can the two requests
be served concurrently if only one copy of each book is available?\n"""

def guard():
    ids = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if not all(u.startswith("GPU-") and len(u) == 40 for u in ids) or len(set(ids)) != len(ids):
        raise RuntimeError("Run via bash run.sh with positive physical IDs")
    physical = []
    for uid in ids:
        row = subprocess.check_output([
            "nvidia-smi", "-i", uid, "--query-gpu=index,uuid",
            "--format=csv,noheader"], text=True).strip()
        idx, check = row.split(", ")
        if int(idx) <= 0 or check != uid:
            raise RuntimeError("Forbidden GPU")
        physical.append(int(idx))
    return physical

def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(MODEL / "tokenizer.json"))

def tokens(tok, s):
    return [100000] + tok.encode(s, add_special_tokens=False).ids
