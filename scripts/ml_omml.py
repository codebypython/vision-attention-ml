"""Native Word OMML (<m:oMath> / <m:oMathPara>) equation builder & DOCX audit utilities."""

from __future__ import annotations

import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

from docx.oxml import ns
from lxml import etree

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
XML_NS = "http://www.w3.org/XML/1998/namespace"

if "m" not in ns.nsmap:
    ns.nsmap["m"] = M_NS


def _w(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


def _m(tag: str) -> str:
    return f"{{{M_NS}}}{tag}"


def _make_rpr(italic: bool = True, bold: bool = False, sz_half_pt: int = 24) -> etree._Element:
    rpr = etree.Element(_w("rPr"))
    rf = etree.SubElement(rpr, _w("rFonts"))
    rf.set(_w("ascii"), "Cambria Math")
    rf.set(_w("hAnsi"), "Cambria Math")
    rf.set(_w("cs"), "Times New Roman")
    if bold:
        etree.SubElement(rpr, _w("b"))
    if italic:
        etree.SubElement(rpr, _w("i"))
    sz = etree.SubElement(rpr, _w("sz"))
    sz.set(_w("val"), str(sz_half_pt))
    szCs = etree.SubElement(rpr, _w("szCs"))
    szCs.set(_w("val"), str(sz_half_pt))
    return rpr


def _ctrl_pr(sz_half_pt: int = 24) -> etree._Element:
    c = etree.Element(_m("ctrlPr"))
    c.append(_make_rpr(italic=True, sz_half_pt=sz_half_pt))
    return c


def mr(text: str, italic: bool = True, bold: bool = False, nor: bool = False, sz_half_pt: int = 24) -> etree._Element:
    """Create an OMML math run <m:r>."""
    el = etree.Element(_m("r"))
    if nor:
        mrpr = etree.SubElement(el, _m("rPr"))
        etree.SubElement(mrpr, _m("nor"))
    el.append(_make_rpr(italic=italic and not nor, bold=bold, sz_half_pt=sz_half_pt))
    t = etree.SubElement(el, _m("t"))
    if text.startswith(" ") or text.endswith(" ") or "  " in text:
        t.set(f"{{{XML_NS}}}space", "preserve")
    t.text = text
    return el


def mop(text: str, sz_half_pt: int = 24) -> etree._Element:
    """Create an upright operator/punctuation math run."""
    return mr(text, italic=False, nor=False, sz_half_pt=sz_half_pt)


def mtext(text: str, sz_half_pt: int = 24) -> etree._Element:
    """Create upright normal text inside OMML (e.g., function names or Vietnamese notes)."""
    return mr(text, italic=False, nor=True, sz_half_pt=sz_half_pt)


def mfrac(num: Iterable[etree._Element], den: Iterable[etree._Element], sz_half_pt: int = 24) -> etree._Element:
    """Create an OMML fraction <m:f>."""
    el = etree.Element(_m("f"))
    fpr = etree.SubElement(el, _m("fPr"))
    fpr.append(_ctrl_pr(sz_half_pt))
    n = etree.SubElement(el, _m("num"))
    for ch in num:
        n.append(ch)
    d = etree.SubElement(el, _m("den"))
    for ch in den:
        d.append(ch)
    return el


def msub(base: Iterable[etree._Element], sub: Iterable[etree._Element], sz_half_pt: int = 24) -> etree._Element:
    el = etree.Element(_m("sSub"))
    pr = etree.SubElement(el, _m("sSubPr"))
    pr.append(_ctrl_pr(sz_half_pt))
    e = etree.SubElement(el, _m("e"))
    for ch in base:
        e.append(ch)
    s = etree.SubElement(el, _m("sub"))
    for ch in sub:
        s.append(ch)
    return el


def msup(base: Iterable[etree._Element], sup: Iterable[etree._Element], sz_half_pt: int = 24) -> etree._Element:
    el = etree.Element(_m("sSup"))
    pr = etree.SubElement(el, _m("sSupPr"))
    pr.append(_ctrl_pr(sz_half_pt))
    e = etree.SubElement(el, _m("e"))
    for ch in base:
        e.append(ch)
    s = etree.SubElement(el, _m("sup"))
    for ch in sup:
        s.append(ch)
    return el


def msubsup(
    base: Iterable[etree._Element],
    sub: Iterable[etree._Element],
    sup: Iterable[etree._Element],
    sz_half_pt: int = 24,
) -> etree._Element:
    el = etree.Element(_m("sSubSup"))
    pr = etree.SubElement(el, _m("sSubSupPr"))
    pr.append(_ctrl_pr(sz_half_pt))
    e = etree.SubElement(el, _m("e"))
    for ch in base:
        e.append(ch)
    sb = etree.SubElement(el, _m("sub"))
    for ch in sub:
        sb.append(ch)
    sp = etree.SubElement(el, _m("sup"))
    for ch in sup:
        sp.append(ch)
    return el


def msqrt(body: Iterable[etree._Element], sz_half_pt: int = 24) -> etree._Element:
    el = etree.Element(_m("rad"))
    pr = etree.SubElement(el, _m("radPr"))
    dh = etree.SubElement(pr, _m("degHide"))
    dh.set(_m("val"), "1")
    pr.append(_ctrl_pr(sz_half_pt))
    etree.SubElement(el, _m("deg"))
    e = etree.SubElement(el, _m("e"))
    for ch in body:
        e.append(ch)
    return el


def mdelim(
    body: Iterable[etree._Element],
    beg: str = "(",
    end: str = ")",
    sz_half_pt: int = 24,
) -> etree._Element:
    el = etree.Element(_m("d"))
    pr = etree.SubElement(el, _m("dPr"))
    bc = etree.SubElement(pr, _m("begChr"))
    bc.set(_m("val"), beg)
    ec = etree.SubElement(pr, _m("endChr"))
    ec.set(_m("val"), end)
    pr.append(_ctrl_pr(sz_half_pt))
    e = etree.SubElement(el, _m("e"))
    for ch in body:
        e.append(ch)
    return el


def mnary(
    body: Iterable[etree._Element],
    sub: Iterable[etree._Element] | None = None,
    sup: Iterable[etree._Element] | None = None,
    chr_val: str = "\u2211",
    sz_half_pt: int = 24,
) -> etree._Element:
    el = etree.Element(_m("nary"))
    pr = etree.SubElement(el, _m("naryPr"))
    c = etree.SubElement(pr, _m("chr"))
    c.set(_m("val"), chr_val)
    ll = etree.SubElement(pr, _m("limLoc"))
    ll.set(_m("val"), "undOvr")
    if sub is None:
        sh = etree.SubElement(pr, _m("subHide"))
        sh.set(_m("val"), "1")
    if sup is None:
        sph = etree.SubElement(pr, _m("supHide"))
        sph.set(_m("val"), "1")
    pr.append(_ctrl_pr(sz_half_pt))
    sb = etree.SubElement(el, _m("sub"))
    for ch in (sub or []):
        sb.append(ch)
    sp = etree.SubElement(el, _m("sup"))
    for ch in (sup or []):
        sp.append(ch)
    e = etree.SubElement(el, _m("e"))
    for ch in body:
        e.append(ch)
    return el


def macc(body: Iterable[etree._Element], chr_val: str = "\u0302", sz_half_pt: int = 24) -> etree._Element:
    el = etree.Element(_m("acc"))
    pr = etree.SubElement(el, _m("accPr"))
    c = etree.SubElement(pr, _m("chr"))
    c.set(_m("val"), chr_val)
    pr.append(_ctrl_pr(sz_half_pt))
    e = etree.SubElement(el, _m("e"))
    for ch in body:
        e.append(ch)
    return el


def build_omath(elements: Iterable[etree._Element]) -> etree._Element:
    om = etree.Element(_m("oMath"))
    for el in elements:
        om.append(el)
    return om


def build_omath_para(elements: Iterable[etree._Element]) -> etree._Element:
    omp = etree.Element(_m("oMathPara"))
    pr = etree.SubElement(omp, _m("oMathParaPr"))
    jc = etree.SubElement(pr, _m("jc"))
    jc.set(_m("val"), "center")
    omp.append(build_omath(elements))
    return omp


def audit_docx_omml(docx_path: str | Path) -> dict[str, int]:
    """Audit generated DOCX for OMML equation count and zero raw LaTeX/emoji/dollar/MSSV."""
    p = Path(docx_path)
    with zipfile.ZipFile(p, "r") as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
    omaths = root.findall(f".//{_m('oMath')}")
    text_all = "".join(t.text or "" for t in root.findall(f".//{_w('t')}"))
    raw_latex = re.findall(r"\\(?:frac|sum|times|pm|alpha|beta|sigma|sqrt)\b", text_all)
    emojis = re.findall(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", text_all)
    dollars = text_all.count("$")
    mssv = re.findall(r"\b102\d{6}\b", text_all)
    field_errs = re.findall(r"Error!\s*(?:Reference|Bookmark|Unknown)", text_all)
    res = {
        "omath_count": len(omaths),
        "raw_latex": len(raw_latex),
        "emojis": len(emojis),
        "dollars": dollars,
        "mssv": len(mssv),
        "field_errors": len(field_errs),
    }
    if any(res[k] > 0 for k in ("raw_latex", "emojis", "dollars", "mssv", "field_errors")):
        raise AssertionError(f"DOCX hygiene audit failed: {res}")
    return res
