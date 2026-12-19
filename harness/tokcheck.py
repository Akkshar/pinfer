"""Token-id parity of `pinfer tokenize` against HF `tokenizers` (PLAN M2).

Both tokenizers read the same Qwen3 vocabulary (the GGUF on one side,
`tokenizer.json` on the other).  The corpus is

  * the whole wikitext-2 test set as one string, and every line of it;
  * an edge corpus: CJK, emoji, whitespace runs, digits, special tokens,
    contractions, control characters, combining marks, long runs, and invalid
    UTF-8 byte strings;
  * seeded random strings and random bytes.

HF `tokenizers` normalises text to NFC before it does anything else; llama.cpp
(the reference for the benchmark) and pinfer do not.  So each item is compared
twice:

  strict   pinfer vs HF with the normalizer removed: must be identical on
           every item;
  default  pinfer vs HF as shipped: must be identical on every item whose
           text is already NFC; items that NFC changes are listed.

Invalid UTF-8 is decoded with errors="replace" before HF sees it, and pinfer
does the equivalent (U+FFFD per maximal invalid subsequence).  Decoding is
checked as well: pinfer's decode of the HF ids equals HF's decode.

    python harness/tokcheck.py --gguf M.gguf --hf tokenizer.json --wikitext wiki.test.raw
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import subprocess
import sys
import tempfile
import time
import unicodedata
from importlib import metadata
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

SPECIALS = [
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>",
    "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>",
    "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", "<tool_call>",
    "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
    "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>", "<think>", "</think>",
]


def edge_corpus() -> list[tuple[str, bytes]]:
    """Hand-written cases; every item is raw bytes (valid UTF-8 unless the name says otherwise)."""
    items: list[tuple[str, bytes]] = []

    def add(name: str, s: str) -> None:
        items.append((name, s.encode("utf-8")))

    def add_raw(name: str, b: bytes) -> None:
        items.append((name, b))

    add("empty", "")
    add("single space", " ")
    add("single newline", "\n")
    for i, s in enumerate(["Hello, world!", "The quick brown fox jumps over the lazy dog.", "don't can't I'll we've he's they're I'm you'd",
                           "DON'T I'LL WE'VE HE'S THEY'RE I'M YOU'D", "it’s ‘quoted’ “text” — dash – en … ellipsis",
                           "x=1+2*3-4/5; f(a,b)[c]{d}<e>", "https://example.com/a/b?c=d&e=f#g", "C:\\Users\\x\\file.txt",
                           "snake_case camelCase PascalCase kebab-case SCREAMING_CASE", "def f(x):\n    return x * 2\n",
                           "#include <stdio.h>\nint main(void) { return 0; }\n", "<html><body class=\"a\">hi</body></html>",
                           "SELECT * FROM t WHERE a = 'b' AND c > 10;", "price: $1,234.56 (€99, ¥100, £5)", "50% off!!! ???...",
                           "a.b.c.d", "...", "---", "***", "~!@#$%^&*()_+`-=[]\\{}|;':\",./<>?"]):
        add(f"ascii {i}", s)
    # Contractions in every case and with the typographic apostrophe.
    for suffix in ["s", "t", "re", "ve", "m", "ll", "d", "S", "T", "RE", "VE", "M", "LL", "D", "Re", "vE", "lL"]:
        add(f"contraction 'x {suffix}", f"it'{suffix} and it'{suffix}x '{suffix}")
    add("typographic apostrophe", "don’t I’ll we’ve")
    # CJK and other scripts.
    add("chinese", "今天天气很好，我们一起去公园玩吧。你好，世界！")
    add("japanese", "吾輩は猫である。名前はまだ無い。ひらがな カタカナ ｶﾀｶﾅ 漢字")
    add("korean", "안녕하세요 세계! 한국어 텍스트입니다. 한글 자모: ㅎㅏㄴㄱㅡㄹ")
    add("thai", "สวัสดีชาวโลก ภาษาไทยไม่มีช่องว่าง")
    add("arabic", "مرحبا بالعالم 123 ٣٤٥ اختبار")
    add("hebrew", "שלום עולם 123")
    add("hindi", "नमस्ते दुनिया यह एक परीक्षण है")
    add("cyrillic", "Привет, мир! Это проверка. ЁЖИК ёжик")
    add("greek", "Γειά σου Κόσμε ΣΊΣΥΦΟΣ σίσυφος ς")
    add("mixed scripts", "Hello 世界 Привет 🌍 مرحبا")
    add("fullwidth", "ＡＢＣ　ｄｅｆ １２３ ！？")
    # Emoji.
    add("emoji simple", "🙂😀😂🥲🤔")
    add("emoji zwj", "👨‍👩‍👧‍👦 👩🏽‍💻 🏳️‍🌈 ❤️‍🔥")
    add("emoji flags", "🇮🇳🇺🇸🇯🇵 🇬🇧")
    add("emoji skin tones", "👍🏻👍🏼👍🏽👍🏾👍🏿")
    add("emoji keycaps", "1️⃣2️⃣3️⃣ #️⃣ *️⃣")
    add("emoji text", "Great job 👍! See you at 5pm 🕔, bring 🍕 and 🍺.")
    add("astral plane", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢 𝒎𝒂𝒕𝒉 𠮷野家 \U0001F600 \U0010FFFF")
    # Whitespace.
    for n in (1, 2, 3, 4, 7, 8, 16, 31, 32, 33, 100):
        add(f"spaces x{n} then word", " " * n + "word")
        add(f"word then spaces x{n}", "word" + " " * n)
        add(f"word spaces x{n} word", "a" + " " * n + "b")
    for n in (1, 2, 3, 10, 100):
        add(f"newlines x{n}", "a" + "\n" * n + "b")
        add(f"crlf x{n}", "a" + "\r\n" * n + "b")
        add(f"cr x{n}", "a" + "\r" * n + "b")
        add(f"tabs x{n}", "a" + "\t" * n + "b")
    add("mixed whitespace", "a \t \n \r\n \u00a0 \u2003 \u3000 b")
    add("unicode spaces", "a\u00a0b\u1680c\u2000d\u2001e\u2002f\u2003g\u2009h\u200ai\u202fj\u205fk\u3000l")
    add("zero width", "a\u200bb\u200cc\u200dd\u2060e\ufeff f")
    add("line separators", "a\u2028b\u2029c\u0085d\u000be\u000cf")
    add("trailing space after punct", "end. \n \n next")
    add("space before newline", "a \nb \n\nc  \n\n d")
    add("only whitespace mixed", " \t\n \r\n  \u00a0")
    add("leading whitespace", "   \n\n  indented")
    # Digits.
    add("digits ascii", "0123456789 1234567890123456789012345678901234567890")
    add("digits arabic-indic", "٠١٢٣٤٥٦٧٨٩ ۰۱۲۳۴۵۶۷۸۹")
    add("digits fullwidth", "０１２３４５６７８９")
    add("digits other N", "² ³ ¹ ¼ ½ ¾ Ⅷ ⅷ ① ⑳ ㊿ ٣٤")
    add("digits in words", "abc123def 4x4 3.14159 1,000,000 1e-9 0x1F 2024-12-20 12:30:45")
    add("long digit run", "7" * 1000)
    # Special tokens.
    for s in SPECIALS:
        add(f"special {s}", s)
        add(f"special in text {s}", f"before {s} after")
        add(f"special glued {s}", f"word{s}word")
    add("specials adjacent", "".join(SPECIALS))
    add("specials separated", " ".join(SPECIALS))
    add("chat template", "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    add("tool call", "<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>")
    add("partial specials", "<|im_ <|im_start| |im_start|> <im_start> <| |> <|> <<|im_start|>> <|im_start|im_end|>")
    add("fake specials", "<|IM_START|> <|im start|> < |im_start|> <|im_start| > <|endoftext| <endoftext|>")
    add("pad tokens text", "[PAD151669] [PAD151935] [PAD0]")
    add("special twice", "<|im_end|><|im_end|><|im_end|>")
    add("special near newline", "\n<|im_end|>\n\n<|im_start|>\n")
    # Combining marks and normalisation.
    add("precomposed accents (NFC-stable)", "é naïve café résumé Ångström")
    add("combining marks", "a\u0301 e\u0301 o\u0308 n\u0303 Å")  # decomposed: NFC changes these
    add("hangul jamo", "\u1112\u1161\u11ab \u1100\u1173\u11af")
    add("hangul syllables", "한글 가나다")
    add("angstrom/ohm", "\u212b \u2126 \u212a")  # singletons that NFC rewrites
    add("ligatures", "ﬁ ﬂ ﬃ ǆ ㎏ ℃")  # compatibility chars: NFC leaves them alone
    add("lone combining", "\u0301\u0301 a \u0308")
    add("devanagari", "क्षत्रिय किताब")
    # Control characters.
    add("controls", "".join(chr(i) for i in range(0, 32)))
    add("controls in text", "a\x00b\x01c\x1bd\x7fe\x80f\x9fg")
    add("c1 controls", "".join(chr(i) for i in range(0x80, 0xA0)))
    add("nul run", "\x00" * 50)
    add("bom", "\ufeffhello")
    add("replacement char", "\ufffd a \ufffd\ufffd")
    add("private use", "\ue000\uf8ff \U000f0000")
    add("noncharacters", "\ufdd0\ufffe\uffff")
    # Long runs.
    add("long a", "a" * 10000)
    add("long space", " " * 10000)
    add("long space + x", " " * 10000 + "x")
    add("long newline", "\n" * 3000)
    add("long punct", "!" * 5000)
    add("long mixed", "ab" * 5000)
    add("long cjk", "好" * 3000)
    add("long emoji", "🙂" * 2000)
    add("long word", "supercalifragilisticexpialidocious" * 200)
    add("long digits+letters", "a1" * 2000)
    # Invalid UTF-8.
    add_raw("invalid: lone continuation", b"a\x80b\xbfc")
    add_raw("invalid: 0xff 0xfe", b"\xff\xfe abc \xff")
    add_raw("invalid: truncated 2-byte", b"abc\xc3")
    add_raw("invalid: truncated 3-byte", b"abc\xe2\x82")
    add_raw("invalid: truncated 4-byte", b"abc\xf0\x9f\x99")
    add_raw("invalid: truncated then ascii", b"\xe2\x82 abc \xf0\x9f def")
    add_raw("invalid: overlong 2-byte", b"a\xc0\x80b\xc1\xbfc")
    add_raw("invalid: overlong 3-byte", b"a\xe0\x80\x80b\xe0\x9f\xbfc")
    add_raw("invalid: overlong 4-byte", b"a\xf0\x80\x80\x80b\xf0\x8f\xbf\xbfc")
    add_raw("invalid: surrogate", b"a\xed\xa0\x80b\xed\xbf\xbfc")
    add_raw("invalid: above U+10FFFF", b"a\xf4\x90\x80\x80b\xf5\x80\x80\x80c")
    add_raw("invalid: 5/6-byte forms", b"a\xf8\x88\x80\x80\x80b\xfc\x84\x80\x80\x80\x80c")
    add_raw("invalid: valid then bad then valid", "日本".encode() + b"\xff" + "語".encode() + b"\xe6\x97")
    add_raw("invalid: bad lead then valid continuation", b"\xe6\x97\xe6\x97\xa5")
    add_raw("invalid: run of 0xff", b"\xff" * 100)
    add_raw("invalid: all continuation bytes", bytes(range(0x80, 0xC0)))
    add_raw("invalid: all lead bytes", bytes(range(0xC0, 0x100)))
    add_raw("invalid: bom bytes alone", b"\xef\xbb")
    add_raw("invalid: bytes 0..255", bytes(range(256)))
    add_raw("invalid: inside special", b"<|im_\xffstart|> <|im_start|\xff>")
    add_raw("invalid: next to special", b"\xff<|im_start|>\xe2<|im_end|>\x80")
    return items


def random_corpus(seed: int, n_text: int, n_bytes: int) -> list[tuple[str, bytes]]:
    rng = random.Random(seed)
    pieces = (
        ["a", "b", "the", "The", "ing", "tion", " ", "  ", "   ", "\n", "\n\n", "\r\n", "\t", "'s", "'t", "'ll", "n't", ".", ",", "!", "?", ";",
         "(", ")", "-", "_", "/", "0", "1", "42", "2024", "é", "ü", "ß", "日", "本", "語", "한", "ж", "я", "α", "ا", "🙂", "👍🏽", "\u00a0",
         "\u200b", "\u0301", "\u3000", "\x00", "\x7f", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|", "|>", "<", ">"]
        + [chr(c) for c in range(0x21, 0x7F)]
    )
    items = []
    for i in range(n_text):
        k = rng.randint(1, 40)
        items.append((f"random text {i}", "".join(rng.choice(pieces) for _ in range(k)).encode()))
    for i in range(n_bytes):
        k = rng.randint(1, 60)
        items.append((f"random bytes {i}", bytes(rng.getrandbits(8) for _ in range(k))))
    # Random scalar values from the whole of Unicode (surrogates excluded).
    for i in range(n_text // 4):
        k = rng.randint(1, 30)
        cps = []
        while len(cps) < k:
            cp = rng.randint(0, 0x10FFFF)
            if not 0xD800 <= cp <= 0xDFFF:
                cps.append(cp)
        items.append((f"random scalars {i}", "".join(map(chr, cps)).encode()))
    return items


def wikitext_items(path: Path) -> list[tuple[str, bytes]]:
    raw = path.read_bytes()
    items = [("wikitext full", raw)]
    for i, line in enumerate(raw.splitlines(keepends=True)):
        items.append((f"wikitext line {i + 1}", line))
    return items


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def find_pinfer(explicit: str | None) -> Path:
    cands = [Path(explicit)] if explicit else []
    if os.environ.get("PINFER_BIN"):
        cands.append(Path(os.environ["PINFER_BIN"]))
    for profile in ("release", "debug"):
        for exe in ("pinfer", "pinfer.exe"):
            cands.append(ROOT / "target" / profile / exe)
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError("pinfer binary not found; run `cargo build --release -p pinfer-cli` or set PINFER_BIN")


def run_pinfer_lines(pinfer: Path, gguf: Path, lines: list[str], decode: bool) -> list[str]:
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "in.txt"
        f.write_text("\n".join(lines) + "\n", encoding="ascii")
        cmd = [str(pinfer), "tokenize", str(gguf), "--hex-lines", str(f)] + (["--decode"] if decode else [])
        out = subprocess.run(cmd, check=True, capture_output=True).stdout.decode("ascii")
    got = out.split("\n")
    assert got[-1] == "", "output must end with a newline"
    got = got[:-1]
    if len(got) != len(lines):
        raise RuntimeError(f"pinfer printed {len(got)} lines for {len(lines)} inputs")
    return got


def first_divergence(a: list[int], b: list[int]) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def describe(hf: Tokenizer, ours: list[int], theirs: list[int], label: str) -> str:
    i = first_divergence(ours, theirs)
    lo = max(0, i - 3)

    def toks(ids: list[int]) -> str:
        return " ".join(f"{t}:{hf.id_to_token(t)!r}" for t in ids[lo : i + 4])

    return (f"{label}: first difference at token {i} (pinfer {len(ours)} tokens, hf {len(theirs)})\n"
            f"        pinfer: {toks(ours)}\n        hf:     {toks(theirs)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--hf", type=Path, required=True, help="tokenizer.json of the same model")
    ap.add_argument("--wikitext", type=Path, help="wiki.test.raw (omit to run the edge corpus only)")
    ap.add_argument("--pinfer", help="path to the pinfer binary")
    ap.add_argument("--random-text", type=int, default=3000)
    ap.add_argument("--random-bytes", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--log", type=Path)
    args = ap.parse_args()

    pinfer = find_pinfer(args.pinfer)
    hf_default = Tokenizer.from_file(str(args.hf))
    hf_strict = Tokenizer.from_file(str(args.hf))
    hf_strict.normalizer = None

    items: list[tuple[str, bytes]] = []
    if args.wikitext:
        items += wikitext_items(args.wikitext)
    n_wiki = len(items)
    edge = edge_corpus()
    items += edge
    items += random_corpus(args.seed, args.random_text, args.random_bytes)

    t0 = time.time()
    texts = [b.decode("utf-8", errors="replace") for _, b in items]
    enc_strict = [e.ids for e in hf_strict.encode_batch(texts, add_special_tokens=False)]
    enc_default = [e.ids for e in hf_default.encode_batch(texts, add_special_tokens=False)]
    t_hf = time.time() - t0

    t0 = time.time()
    got = run_pinfer_lines(pinfer, args.gguf, [b.hex() for _, b in items], decode=False)
    ours = [[int(x) for x in line.split()] for line in got]
    t_pinfer = time.time() - t0

    # Decode check: pinfer's decode of the ids equals HF's decode of the same ids.
    dec_lines = run_pinfer_lines(pinfer, args.gguf, [" ".join(map(str, ids)) for ids in ours], decode=True)
    dec_ours = [bytes.fromhex(h).decode("utf-8", errors="replace") for h in dec_lines]
    dec_hf = [hf_strict.decode(ids, skip_special_tokens=False) for ids in ours]

    log: list[str] = []
    log.append("# tokcheck: pinfer tokenize vs HF tokenizers")
    log.append(f"# tokenizers {metadata.version('tokenizers')}, python {sys.version.split()[0]}, "
               f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
    log.append(f"gguf: {args.gguf.name} sha256 {sha256(args.gguf)}")
    log.append(f"tokenizer.json: sha256 {sha256(args.hf)}")
    if args.wikitext:
        log.append(f"wikitext: {args.wikitext.name} sha256 {sha256(args.wikitext)} ({args.wikitext.stat().st_size} bytes)")
    log.append(f"items: {len(items)} = {n_wiki} wikitext + {len(edge)} edge + {len(items) - n_wiki - len(edge)} random "
               f"(seed {args.seed}); HF {t_hf:.1f} s, pinfer {t_pinfer:.1f} s")
    if args.wikitext:
        log.append(f"wikitext full: {len(ours[0])} tokens")
    log.append(f"total tokens compared: {sum(len(x) for x in ours)}")

    bad_strict = [i for i in range(len(items)) if ours[i] != enc_strict[i]]
    nfc_stable = [unicodedata.normalize("NFC", t) == t for t in texts]
    bad_default = [i for i in range(len(items)) if ours[i] != enc_default[i]]
    bad_default_nfc = [i for i in bad_default if nfc_stable[i]]
    nfc_changed = [i for i in range(len(items)) if not nfc_stable[i]]
    bad_decode = [i for i in range(len(items)) if dec_ours[i] != dec_hf[i]]
    bad_roundtrip = [i for i in range(len(items)) if dec_ours[i] != texts[i]]

    log.append("")
    log.append(f"strict  (HF without the NFC normalizer): {len(items) - len(bad_strict)}/{len(items)} identical")
    for i in bad_strict[:20]:
        log.append(f"  MISMATCH [{items[i][0]}] " + describe(hf_default, ours[i], enc_strict[i], "strict"))
    log.append(f"default (HF as shipped, NFC): {len(items) - len(bad_default)}/{len(items)} identical; "
               f"{len(nfc_changed)} items are changed by NFC, {len(bad_default) } differ")
    for i in bad_default_nfc[:20]:
        log.append(f"  UNEXPLAINED [{items[i][0]}] " + describe(hf_default, ours[i], enc_default[i], "default"))
    explained = [i for i in bad_default if not nfc_stable[i]]
    for i in explained[:12]:
        log.append(f"  differs only because NFC rewrites the text: [{items[i][0]}]")
    if len(explained) > 12:
        log.append(f"  ... and {len(explained) - 12} more such items (all inputs that are not NFC)")
    log.append(f"decode: pinfer decode == HF decode on {len(items) - len(bad_decode)}/{len(items)} id lists")
    for i in bad_decode[:10]:
        log.append(f"  DECODE MISMATCH [{items[i][0]}] pinfer {dec_ours[i][:60]!r} hf {dec_hf[i][:60]!r}")
    log.append(f"round trip: decode(encode(x)) == x on {len(items) - len(bad_roundtrip)}/{len(items)} items "
               f"(invalid UTF-8 compared after errors='replace')")
    for i in bad_roundtrip[:10]:
        log.append(f"  ROUND TRIP MISMATCH [{items[i][0]}]")
    ok = not bad_strict and not bad_default_nfc and not bad_decode and not bad_roundtrip
    log.append("")
    log.append("RESULT: " + ("PASS" if ok else "FAIL"))
    text = "\n".join(log) + "\n"
    print(text)
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(text, encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
