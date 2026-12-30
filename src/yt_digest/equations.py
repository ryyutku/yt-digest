# src/yt_digest/equations.py

"""Turn the LaTeX that models write into Word equations or readable text.

LaTeX is parsed to MathML by latex2mathml; this module maps MathML to Word's
own format (OMML), or to Unicode text for places that can't show equations.
"""
from __future__ import annotations

import re
from xml.etree import ElementTree

from docx.oxml import OxmlElement
from docx.oxml.ns import qn

# \(..\), \[..\], $$..$$, and $..$ when it looks like math rather than prices.
MATH = (
    r"(?<!\\)\\\((?P<m1>.+?)\\\)|(?<!\\)\\\[(?P<m2>.+?)\\\]|\$\$(?P<m3>.+?)\$\$"
    r"|(?<![\\\w$])\$(?!\s)(?P<m4>[^$\n]*[\\^_=][^$\n]*|[A-Za-z])(?<![\s\\])\$(?!\w)"
)
_MATH_RE = re.compile(MATH)
_BLOCK_RE = re.compile(
    r"(?<!\\)\\\[.*?\\\]|\$\$.*?\$\$"
    r"|\\begin\{(equation|align|gather)(\*?)\}.*?\\end\{\1\2\}", re.DOTALL)
_ENV_RE = re.compile(r"\\(begin|end)\{(equation|align|gather)\*?\}")
# "\frac" in badly escaped JSON arrives as a form feed followed by "rac".
_LOST_BACKSLASH = {
    "\f": ("f", r"(?=rac|orall)"), "\b": ("b", r"(?=eta|ar|inom|egin|ig|f\{|oldsymbol)"),
    "\t": ("t", r"(?=heta|au\b|imes|ext\{|ilde|o\b|frac)"), "\r": ("r", r"(?=ho\b|ight)"),
}


def tidy(markdown: str) -> str:
    """Repair lost backslashes and put each multi-line equation on one line."""
    for char, (letter, follows) in _LOST_BACKSLASH.items():
        markdown = re.sub(re.escape(char) + follows, lambda _m, x=letter: "\\" + x, markdown)
    markdown = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", markdown)  # not allowed in Word files

    def one_line(m: re.Match) -> str:
        text = " ".join(m[0].split())
        if not m[1]:
            return text
        body = _ENV_RE.sub("", text).strip()
        if m[1] != "equation":
            body = rf"\begin{{aligned}}{body}\end{{aligned}}"
        return rf"\[{body}\]"
    return _BLOCK_RE.sub(one_line, markdown)


def latex_in(m: re.Match) -> str | None:
    """The LaTeX inside a match of MATH, or None if another pattern matched."""
    return m["m1"] or m["m2"] or m["m3"] or m["m4"]


def plain(text: str) -> str:
    """Replace every equation in `text` with readable Unicode."""
    return _MATH_RE.sub(lambda m: to_text(latex_in(m)), text)


# --- parsing -----------------------------------------------------------------


def _parse(latex: str) -> list[ElementTree.Element]:
    from latex2mathml.converter import convert

    # latex2mathml has no "aligned"; a two-column table looks the same.
    latex = re.sub(r"\\begin\{(aligned|align|split|gathered)\*?\}",
                   r"\\begin{array}{rlrlrl}", latex.strip())
    latex = re.sub(r"\\end\{(aligned|align|split|gathered)\*?\}", r"\\end{array}", latex)
    root = ElementTree.fromstring(convert(latex))
    for el in root.iter():
        el.tag = el.tag.rsplit("}", 1)[-1]
    return list(root)


def _text(el: ElementTree.Element) -> str:
    return "".join(el.itertext()).strip()


_BIG = set("∑∏∐∫∬∭∮⋃⋂⨁⨂")
_INTEGRALS = set("∫∬∭∮")
_LIMITS = {"lim", "max", "min", "sup", "inf", "argmax", "argmin", "limsup", "liminf"}
_OPEN, _CLOSE = "([{⟨⌊⌈", ")]}⟩⌋⌉"
_STOP = set("=<>≤≥≈≠≡→⇒,;")
_ACCENTS = {
    "^": "\u0302", "ˆ": "\u0302", "~": "\u0303", "˜": "\u0303", "¯": "\u0305", "―": "\u0305",
    "‾": "\u0305", "_": "\u0305", "→": "\u20d7", "˙": "\u0307", "¨": "\u0308", "ˇ": "\u030c",
}
_ROWS = {"mrow", "mstyle", "mpadded", "math", "menclose", "mtd", "semantics"}


def _children(el: ElementTree.Element) -> list[ElementTree.Element]:
    """Children, looking through a row that only wraps another row."""
    kids = list(el)
    return _children(kids[0]) if len(kids) == 1 and kids[0].tag in _ROWS else kids


def _group(el: ElementTree.Element) -> list[ElementTree.Element]:
    return _children(el) if el.tag in _ROWS else [el]


def _big_operator(el: ElementTree.Element):
    """(symbol, below, above) if `el` is an integral, sum or similar."""
    base = el[0] if el.tag in ("msub", "msup", "msubsup", "munder", "mover", "munderover") else el
    if base.tag not in ("mo", "mi") or _text(base) not in _BIG:
        return None
    parts = list(el)[1:] if base is not el else []
    if el.tag in ("msup", "mover"):
        return _text(base), None, parts[0]
    return _text(base), parts[0] if parts else None, parts[1] if len(parts) > 1 else None


def _reach(nodes: list, start: int, symbol: str) -> int:
    """Index where the expression under a sum or integral ends."""
    depth, i = 0, start
    while i < len(nodes):
        t = _text(nodes[i]) if nodes[i].tag == "mo" else ""
        if t in _OPEN and t:
            depth += 1
        elif t in _CLOSE and t:
            if depth == 0:
                break
            depth -= 1
        elif depth == 0 and i > start and t and (
            t in _STOP or (t in "+-−" and symbol not in _INTEGRALS)
        ):
            break
        i += 1
    return i


def _fence(nodes: list, i: int):
    """(opening, inner, closing, next index) if a stretchy bracket starts at i."""
    el = nodes[i]
    if el.tag != "mo":
        return None
    if el.get("form") == "prefix" and el.get("fence") == "true":
        depth = 0
        for j in range(i + 1, len(nodes)):
            if nodes[j].tag == "mo" and nodes[j].get("fence") == "true":
                if nodes[j].get("form") == "prefix":
                    depth += 1
                elif depth:
                    depth -= 1
                else:
                    return _text(el), nodes[i + 1:j], _text(nodes[j]), j + 1
        return _text(el), nodes[i + 1:], "", len(nodes)
    # Matrices and binomials carry plain brackets around a single table or fraction.
    if i + 2 < len(nodes) and nodes[i + 2].tag == "mo" and (
        nodes[i + 1].tag == "mtable" or nodes[i + 1].get("linethickness") == "0"
    ):
        return _text(el), [nodes[i + 1]], _text(nodes[i + 2]), i + 3
    return None


# --- Word --------------------------------------------------------------------


def _m(tag: str, *children, **attrs):
    el = OxmlElement(f"m:{tag}")
    for key, value in attrs.items():
        el.set(qn(f"m:{key}"), value)
    el.extend([c for c in children if c is not None])
    return el


def _run(text: str, style: str | None = None, script: str | None = None, words: bool = False):
    props = _m("rPr")
    if words:
        props.append(_m("nor"))
    else:
        if script:
            props.append(_m("scr", val=script))
        if style:
            props.append(_m("sty", val=style))
    font = OxmlElement("w:rPr")
    names = OxmlElement("w:rFonts")
    for a in ("w:ascii", "w:hAnsi"):
        names.set(qn(a), "Cambria Math")
    font.append(names)
    t = _m("t")
    t.text = text
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    return _m("r", props, font, t)


def _arg(tag: str, nodes: list):
    return _m(tag, *_omml(nodes))


def _delimited(opening: str, inner: list, closing: str):
    props = _m("dPr", _m("begChr", val=opening), _m("endChr", val=closing))
    return _m("d", props, _m("e", *inner))


def _omml(nodes: list) -> list:
    out, i = [], 0
    while i < len(nodes):
        fence = _fence(nodes, i)
        if fence:
            opening, inner, closing, i = fence
            out.append(_delimited(opening, _omml(inner), closing))
            continue
        el = nodes[i]
        i += 1
        big = _big_operator(el)
        if big:
            symbol, below, above = big
            end = _reach(nodes, i, symbol)
            props = _m(
                "naryPr", _m("chr", val=symbol),
                _m("limLoc", val="subSup" if symbol in _INTEGRALS else "undOvr"),
                _m("subHide", val="0" if below is not None else "1"),
                _m("supHide", val="0" if above is not None else "1"),
            )
            out.append(_m(
                "nary", props,
                _arg("sub", _group(below) if below is not None else []),
                _arg("sup", _group(above) if above is not None else []),
                _arg("e", nodes[i:end]),
            ))
            i = end
            continue
        out += _omml_one(el)
    return out


def _omml_one(el: ElementTree.Element) -> list:
    tag = el.tag
    if tag in _ROWS or tag == "mphantom":
        return _omml(list(el))
    if tag == "mtext":
        return [_run("".join(el.itertext()), words=True)]
    if tag == "mspace":
        return [_run("\u2009")] if not el.get("width", "").startswith("-") else []
    if tag in ("mi", "mn", "mo"):
        text = _text(el)
        if not text:
            return []
        script = {"script": "script", "double-struck": "double-struck", "fraktur": "fraktur",
                  "sans-serif": "sans-serif", "monospace": "monospace"}.get(el.get("mathvariant", ""))
        if "bold" in el.get("mathvariant", ""):
            return [_run(text, "b")]
        upright = script or tag == "mn" or (len(text) > 1 and text.isalpha())
        if len(text) > 1 and text.isalpha():
            text += "\u2009"  # "ln x", not "lnx"
        return [_run(text, "p" if upright else None, script)]
    if tag == "mfrac":
        bar = _m("fPr", _m("type", val="noBar")) if el.get("linethickness") == "0" else None
        return [_m("f", bar, _arg("num", _group(el[0])), _arg("den", _group(el[1])))]
    if tag == "msqrt":
        return [_m("rad", _m("radPr", _m("degHide", val="1")), _m("deg"), _arg("e", list(el)))]
    if tag == "mroot":
        return [_m("rad", _arg("deg", _group(el[1])), _arg("e", _group(el[0])))]
    if tag == "mtable":
        rows = [_m("mr", *(_arg("e", list(cell)) for cell in row)) for row in el]
        columns = max((len(row) for row in el), default=1)
        for mr in rows:  # Word needs every row to be the same length
            mr.extend([_m("e") for _ in range(columns - len(mr))])
        first = el[0] if len(el) else []
        kinds = [first[c].get("columnalign", "center") if c < len(first) else "center"
                 for c in range(columns)]
        cols = [_m("mc", _m("mcPr", _m("count", val="1"), _m("mcJc", val=k))) for k in kinds]
        return [_m("m", _m("mPr", _m("mcs", *cols)), *rows)]
    if tag in ("msub", "munder") and _text(el[0]).replace(" ", "") in _LIMITS:
        return [_m("limLow", _m("e", _run(_text(el[0]), "p")), _arg("lim", _group(el[1]))),
                _run("\u2009")]
    if tag == "msub":
        return [_m("sSub", _arg("e", _group(el[0])), _arg("sub", _group(el[1])))]
    if tag == "msup":
        return [_m("sSup", _arg("e", _group(el[0])), _arg("sup", _group(el[1])))]
    if tag == "msubsup":
        return [_m("sSubSup", _arg("e", _group(el[0])), _arg("sub", _group(el[1])),
                   _arg("sup", _group(el[2])))]
    if tag == "munderover":
        low = _m("limLow", _arg("e", _group(el[0])), _arg("lim", _group(el[1])))
        return [_m("limUpp", _m("e", low), _arg("lim", _group(el[2])))]
    if tag in ("mover", "munder"):
        mark = _text(el[1])
        if tag == "mover" and mark in _ACCENTS:
            return [_m("acc", _m("accPr", _m("chr", val=_ACCENTS[mark])), _arg("e", _group(el[0])))]
        if mark in ("⏞", "⏟"):
            top = "top" if tag == "mover" else "bot"
            return [_m("groupChr", _m("groupChrPr", _m("chr", val=mark), _m("pos", val=top)),
                       _arg("e", _group(el[0])))]
        return [_m("limUpp" if tag == "mover" else "limLow",
                   _arg("e", _group(el[0])), _arg("lim", _group(el[1])))]
    return [_run(_text(el))] if _text(el) else []


def to_omml(latex: str):
    """A Word <m:oMath> element, or None if the LaTeX can't be converted."""
    try:
        content = _omml(_parse(latex))
    except Exception:  # noqa: BLE001 - models write invalid LaTeX now and then
        return None
    return _m("oMath", *content) if content else None


# --- text --------------------------------------------------------------------

_SUP = dict(zip("0123456789+-−=()abcdefghijklmnoprstuvwxyzTVW*′",
                "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻᵀⱽᵂ*′"))
_SUB = dict(zip("0123456789+-−=()aehijklmnoprstuvxβρ", "₀₁₂₃₄₅₆₇₈₉₊₋₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓᵦᵨ"))
_SPACED = set("∣=<>≤≥≈≠≡→⇒←∈∉⊂⊆∪∩±×·+-−∼∝")


def _script(text: str, table: dict, mark: str) -> str:
    text = text.replace(" ", "")
    if all(c in table for c in text):
        return "".join(table[c] for c in text)
    return f"{mark}{text}" if len(text) == 1 else f"{mark}({text})"


def _wrap(text: str) -> str:
    return f"({text})" if re.search(r"[ +\-−=/]", text) else text


def _flat(nodes: list) -> str:
    out = ""
    for el in nodes:
        tag, t = el.tag, _text(el)
        if tag == "mo":
            unary = not out or out[-1] in "([{,= "
            if t in _SPACED and t and not (unary and t in "+-−±"):
                out = out.rstrip() + f" {t} "
            else:
                out += t + (" " if t == "," or len(t) > 1 and t.isalpha() else "")
        elif tag == "mi" and len(t) > 1 and t.isalpha():
            out += t + " "
        elif tag == "mspace":
            out += "" if out.endswith(" ") else " "
        elif tag == "mtext":
            out += "".join(el.itertext()).replace("\xa0", " ")
        elif tag in _ROWS:
            out += _flat(list(el))
        elif tag == "mfrac":
            top, bottom = (_flat(_group(part)).strip() for part in el)
            half = f"{_wrap(top)}/{_wrap(bottom)}"
            out += f"({half})" if half.replace("/", "").isdigit() else half
        elif tag == "msqrt":
            out += f"√({_flat(list(el)).strip()})"
        elif tag == "mroot":
            out += _script(_flat(_group(el[1])), _SUP, "^") + f"√({_flat(_group(el[0])).strip()})"
        elif tag == "mtable":
            rows = [", ".join(_flat(list(c)).strip() for c in row) for row in el]
            out += "; ".join(rows)
        elif tag in ("mover", "munder") and _text(el[1]) in _ACCENTS:
            base = _flat(_group(el[0])).strip()
            out += "".join(c + _ACCENTS[_text(el[1])] for c in base)
        elif tag in ("mover", "munder") and _text(el[1]) in ("⏞", "⏟"):
            out += _flat(_group(el[0]))
        elif tag in ("msub", "munder"):
            out += _flat([el[0]]).strip() + _script(_flat(_group(el[1])), _SUB, "_")
            out += " " if _text(el[0]).isalpha() and len(_text(el[0])) > 1 else ""
        elif tag in ("msup", "mover"):
            out += _flat([el[0]]).strip() + _script(_flat(_group(el[1])), _SUP, "^")
        elif tag in ("msubsup", "munderover"):
            out += (_flat([el[0]]).strip() + _script(_flat(_group(el[1])), _SUB, "_")
                    + _script(_flat(_group(el[2])), _SUP, "^"))
        else:
            out += t
    return out


def to_text(latex: str) -> str:
    """Readable Unicode, such as "dSₜ = μSₜdt"."""
    try:
        return " ".join(_flat(_parse(latex)).split()) or latex.strip()
    except Exception:  # noqa: BLE001
        return latex.strip()

# --- inline Markdown ---------------------------------------------------------

_INLINE_RE = re.compile(
    MATH + r"|`(?P<code>[^`]+)`|\*\*(?P<bold>.+?)\*\*"
    r"|(?<![\w*])\*(?=\S)(?P<italic>[^*]+?)(?<=\S)\*(?![\w*])"
)


def inline_pieces(text: str) -> list[tuple[str, str]]:
    """Split a line of Markdown into (text, "" | "bold" | "italic" | "code" | "math")."""
    pieces: list[tuple[str, str]] = []
    end = 0
    for m in _INLINE_RE.finditer(text):
        pieces.append((text[end:m.start()], ""))
        end = m.end()
        latex = latex_in(m)
        if latex:
            pieces.append((latex, "math"))
        elif m["code"]:
            pieces.append((m["code"], "code"))
        else:
            style = "bold" if m["bold"] else "italic"
            inner, last = m[style], 0
            for eq in _MATH_RE.finditer(inner):
                pieces.append((inner[last:eq.start()].replace("`", ""), style))
                pieces.append((latex_in(eq), "math"))
                last = eq.end()
            pieces.append((inner[last:].replace("`", ""), style))
    pieces.append((text[end:], ""))
    return [p for p in pieces if p[0]]
