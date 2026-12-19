#!/usr/bin/env python3
"""Extract syntax ground truth for the test split of each language.

Output: data/ground_truth/<lang>.json, one entry per test file:
  {file, source, offset, n_bytes, lexer_boundaries, ast_boundaries,
   parser, parse_ok}

Boundary convention: a boundary is a cut position p with 0 < p < n_bytes,
meaning a chunk may end after byte p-1. Lexer boundaries are token end
offsets; AST boundaries are node start and end offsets.

Parsers:
  python     stdlib tokenize (lexer) + ast (AST)
  javascript tree-sitter (leaf nodes = tokens), hand lexer fallback
  csharp     tree-sitter, hand lexer fallback
  java       tree-sitter, hand lexer fallback
Files that fail to parse are recorded with parse_ok=false and empty AST
boundaries; the evaluator excludes them and reports the exclusion rate.
"""
import ast
import io
import json
import re
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits"
OUT = ROOT / "data" / "ground_truth"
LANGS = ["python", "javascript", "csharp", "java"]


# ---------- Python ----------
def python_truth(data: bytes) -> dict:
    text = data.decode("utf-8")
    lines = text.split("\n")
    line_char_start, line_byte_start = [], []
    c = b = 0
    for line in lines:
        line_char_start.append(c)
        line_byte_start.append(b)
        c += len(line) + 1
        b += len(line.encode("utf-8")) + 1

    def byte_off(row: int, col: int) -> int:  # row 1-based, col in chars
        line = lines[row - 1]
        return line_byte_start[row - 1] + len(line[:col].encode("utf-8"))

    def ast_byte_off(row: int, col: int) -> int:
        # CPython ast col_offset/end_col_offset are UTF-8 byte offsets
        # within the line, unlike tokenize columns which are in chars.
        return line_byte_start[row - 1] + col

    n = len(data)
    lexer = set()
    try:
        toks = tokenize.generate_tokens(io.StringIO(text).readline)
        for tok in toks:
            if tok.type in (tokenize.ENCODING, tokenize.ENDMARKER):
                continue
            p = byte_off(tok.end[0], tok.end[1])
            if 0 < p < n:
                lexer.add(p)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return {"lexer_boundaries": sorted(lexer), "ast_boundaries": [],
                "parser": "python-tokenize+ast", "parse_ok": False}
    ast_b = set()
    parse_ok = True
    try:
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if hasattr(node, "lineno") and node.end_lineno is not None:
                for p in (ast_byte_off(node.lineno, node.col_offset),
                          ast_byte_off(node.end_lineno, node.end_col_offset)):
                    if 0 < p < n:
                        ast_b.add(p)
    except SyntaxError:
        parse_ok = False
    return {"lexer_boundaries": sorted(lexer), "ast_boundaries": sorted(ast_b),
            "parser": "python-tokenize+ast", "parse_ok": parse_ok}


# ---------- hand lexer fallback (JS / C# / Java) ----------
TOKEN_RE = re.compile(r"""
    (?P<ws>\s+)
  | (?P<comment>//[^\n]*|/\*.*?\*/)
  | (?P<string>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)
  | (?P<number>\d[\w.]*)
  | (?P<ident>[A-Za-z_$][\w$]*)
  | (?P<op>=>|==={0,1}|!==?|\+\+|--|&&|\|\||<<=?|>>=?|\.\.\.|[-+*/%=<>!&|^~?:;,.(){}\[\]@#])
""", re.VERBOSE | re.DOTALL)


def hand_lexer_truth(data: bytes) -> dict:
    text = data.decode("utf-8", errors="replace")
    # char offsets equal byte offsets only for ASCII; rebuild byte offsets
    # by encoding incrementally per match using a char->byte prefix table.
    prefix = [0] * (len(text) + 1)
    total = 0
    for i, ch in enumerate(text):
        total += len(ch.encode("utf-8"))
        prefix[i + 1] = total
    n = len(data)
    lexer = set()
    for m in TOKEN_RE.finditer(text):
        if m.lastgroup == "ws":
            continue
        p = prefix[m.end()]
        if 0 < p < n:
            lexer.add(p)
    return {"lexer_boundaries": sorted(lexer), "ast_boundaries": [],
            "parser": "hand-lexer (no AST)", "parse_ok": True}


# ---------- tree-sitter ----------
def treesitter_truth(lang: str, data: bytes) -> dict:
    import tree_sitter
    if lang == "javascript":
        import tree_sitter_javascript as m
    elif lang == "csharp":
        import tree_sitter_c_sharp as m
    else:
        import tree_sitter_java as m
    parser = tree_sitter.Parser(tree_sitter.Language(m.language()))
    tree = parser.parse(data)
    n = len(data)
    lexer, ast_b = set(), set()

    def walk(node):
        if node.child_count == 0:
            if 0 < node.end_byte < n:
                lexer.add(node.end_byte)
        else:
            for child in node.children:
                walk(child)
        if node.is_named:
            for p in (node.start_byte, node.end_byte):
                if 0 < p < n:
                    ast_b.add(p)

    walk(tree.root_node)
    return {"lexer_boundaries": sorted(lexer), "ast_boundaries": sorted(ast_b),
            "parser": f"tree-sitter-{lang}", "parse_ok": not tree.root_node.has_error}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    use_ts = "--lexer-only" not in sys.argv
    for lang in LANGS:
        manifest = json.loads((SPLITS / lang / "test_manifest.json").read_text())
        entries, failures = [], 0
        for item in manifest:
            data = (SPLITS / lang / "test_files" / item["file"]).read_bytes()
            if lang == "python":
                truth = python_truth(data)
            elif use_ts:
                try:
                    truth = treesitter_truth(lang, data)
                except ImportError:
                    truth = hand_lexer_truth(data)
            else:
                truth = hand_lexer_truth(data)
            if not truth["parse_ok"]:
                failures += 1
            entries.append({"file": item["file"], "source": item["source"],
                            "offset": item["offset"], "n_bytes": len(data), **truth})
        (OUT / f"{lang}.json").write_text(json.dumps(entries))
        parsers = sorted({e["parser"] for e in entries})
        print(f"{lang}: {len(entries)} files, parse failures {failures}, "
              f"parsers {parsers}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
