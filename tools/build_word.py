"""
Build a Word (.docx) copy of main.tex that looks like main.pdf in any viewer:
- equations: --equations native (default) writes editable Microsoft Word equations; --equations image
    typesets every equation with LaTeX and inserts it as a 300-dpi picture that displays in any viewer
    (LibreOffice, Google Docs, the VS Code Office Viewer) but cannot be edited as an equation;
- figures: single figures are centered and aspect-fitted to A4 margins; multi-panel subfigures are
    arranged in clean borderless grids (1x2, 1x3, 2x2) kept together with their captions;
- citations, equation / table / figure / section references are resolved from main.aux,
    exactly as numbered in main.pdf;
- Times New Roman body text, numbered headings, numbered figure and table captions.
Usage:  python build_word.py <folder containing main.tex, main.aux, paper_figures/> <out.docx>
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, zipfile

_ap = argparse.ArgumentParser(description="Build a Word copy of main.tex")
_ap.add_argument("src", nargs="?", default=".", help="folder with main.tex, main.aux and paper_figures/")
_ap.add_argument("out", nargs="?", default="main.docx", help="output .docx path")
_ap.add_argument("--equations", choices=["native", "image"], default="native",
                 help="native = editable Word equations (open in Microsoft Word); image = LaTeX-typeset pictures that display in any viewer")
_args = _ap.parse_args()
SRC = os.path.abspath(_args.src); OUT = os.path.abspath(_args.out); NATIVE = _args.equations == "native"
for tool in ("pandoc", "pdflatex"):
    if shutil.which(tool) is None: sys.exit(f"'{tool}' not found on PATH; install it first (see the docstring).")
WORK = os.path.join(os.path.dirname(OUT), "_word_build"); os.makedirs(WORK, exist_ok=True)
EQ = os.path.join(WORK, "eq"); os.makedirs(EQ, exist_ok=True)
DPI = 300
TEXT_W_IN = 6.27  # A4 (8.27 in) minus 2 x 1.0 in margins

tex = open(os.path.join(SRC, "main.tex"), encoding="utf-8").read().replace("\r\n", "\n")
aux = open(os.path.join(SRC, "main.aux"), encoding="utf-8", errors="ignore").read()

# ---------- numbers from main.aux ----------
labels = {}
for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", aux):
    labels[m.group(1)] = m.group(2)
cites = dict(re.findall(r"\\bibcite\{([^}]*)\}\{([^}]*)\}", aux))

# ---------- pandoc-friendly source (no \resizebox wrappers, no custom page style) ----------
t2 = re.sub(r"\\resizebox\{\\textwidth\}\{!\}\{%\n", "", tex)
t2 = re.sub(r"\\end\{tabular\}%\n\s*\}\n", r"\\end{tabular}\n", t2)
t2 = t2.replace("\\thispagestyle{firstpage}", "")
t2 = re.sub(r"\\cmidrule(\([a-z]*\))?\{[^}]*\}", "", t2)
open(os.path.join(SRC, "_pandoc_src.tex"), "w", encoding="utf-8").write(t2)
ast = json.loads(subprocess.run(["pandoc", "_pandoc_src.tex", "-f", "latex", "-t", "json"], cwd=SRC,
                                capture_output=True, text=True, check=True).stdout)

def clean_math_tex(s: str) -> str:
    """Normalize Pandoc 3.x display math environments so they compile cleanly inside $...$ and OMML."""
    s = re.sub(r"\\label\{[^}]*\}", "", s)
    s = s.replace("\\nonumber", "").replace("\\notag", "")
    s = re.sub(r"\\begin\{equation\*?\}", "", s)
    s = re.sub(r"\\end\{equation\*?\}", "", s)
    s = re.sub(r"\\begin\{align\*?\}", r"\\begin{aligned}", s)
    s = re.sub(r"\\end\{align\*?\}", r"\\end{aligned}", s)
    s = re.sub(r"\\begin\{gather\*?\}", r"\\begin{gathered}", s)
    s = re.sub(r"\\end\{gather\*?\}", r"\\end{gathered}", s)
    s = re.sub(r"\\begin\{multline\*?\}", r"\\begin{aligned}", s)
    s = re.sub(r"\\end\{multline\*?\}", r"\\end{aligned}", s)
    s = re.sub(r"\n\s*\n", "\n", s).strip()
    if s.startswith(r"\[") and s.endswith(r"\]"):
        s = s[2:-2].strip()
    return s

# ---------- collect maths ----------
snips = {}   # key -> (mode, raw_tex)
def key_of(mode, s): return hashlib.md5((mode + "|" + clean_math_tex(s)).encode()).hexdigest()[:16]
def collect(x):
    if isinstance(x, dict):
        if x.get("t") == "Math":
            mode = x["c"][0]["t"]; s = x["c"][1]
            snips[key_of(mode, s)] = (mode, clean_math_tex(s))
        for v in x.values(): collect(v)
    elif isinstance(x, list):
        for v in x: collect(v)
collect(ast["blocks"])

# ---------- typeset every snippet once with the report's fonts (image mode only) ----------
if NATIVE: snips = {}
pre = r"""\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb}
\IfFileExists{newtxtext.sty}{\usepackage{newtxtext,newtxmath}}{\usepackage{mathptmx}}
\usepackage[active,tightpage]{preview}
\setlength{\PreviewBorder}{0.3pt}
\newsavebox\eqbox
\begin{document}
"""
order = list(snips.keys())
cache_file = os.path.join(EQ, "depths.json")
try:
    cache = json.load(open(cache_file))
except Exception:
    cache = {}
todo = [k for k in order if not (k in cache and os.path.exists(os.path.join(EQ, k + ".png")))]
body = []
for k in todo:
    mode, s = snips[k]
    inner = ("$\\displaystyle " + s + "$") if mode == "DisplayMath" else ("$" + s + "$")
    body.append("\\sbox\\eqbox{" + inner + "}\\typeout{SNIPBOX \\the\\ht\\eqbox\\space\\the\\dp\\eqbox}\\begin{preview}\\usebox\\eqbox\\end{preview}\n")
nerr = 0
if todo:
    open(os.path.join(WORK, "snips.tex"), "w", encoding="utf-8").write(pre + "".join(body) + "\\end{document}\n")
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "snips.tex"], cwd=WORK, capture_output=True, text=True)
    log = open(os.path.join(WORK, "snips.log"), encoding="utf-8", errors="ignore").read()
    nerr = log.count("\n! ")
    depths = [float(m.group(2)) for m in re.finditer(r"SNIPBOX ([0-9.]+)pt ([0-9.]+)pt", log)]
    assert len(depths) == len(todo), (len(depths), len(todo))
    from pypdf import PdfReader
    npages = len(PdfReader(os.path.join(WORK, "snips.pdf")).pages)
    assert npages == len(todo), f"snippet pages {npages} != snippets {len(todo)} (LaTeX errors: {nerr})"
    tmpdir = os.path.join(WORK, "raster"); shutil.rmtree(tmpdir, ignore_errors=True); os.makedirs(tmpdir)
    try:
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz
        doc = fitz.open(os.path.join(WORK, "snips.pdf"))
        for i, page in enumerate(doc):
            page.get_pixmap(dpi=DPI, alpha=False).save(os.path.join(tmpdir, "s-%05d.png" % (i + 1)))
        doc.close()
    except ImportError:
        subprocess.run(["pdftoppm", "-r", str(DPI), "-png", "snips.pdf", os.path.join(tmpdir, "s")], cwd=WORK, check=True)
    pngs = sorted(os.listdir(tmpdir), key=lambda n: int(re.findall(r"\d+", n)[-1]))
    for k, fn, dp in zip(todo, pngs, depths):
        shutil.move(os.path.join(tmpdir, fn), os.path.join(EQ, k + ".png")); cache[k] = dp
    json.dump(cache, open(cache_file, "w"))
from PIL import Image
img_of = {}
for k in order:
    p = os.path.join(EQ, k + ".png"); w, h = Image.open(p).size
    img_of[k] = (p, w / DPI, h / DPI, cache[k] + 0.3)
n_new = len(todo)

# ---------- figure sizing & grid helpers ----------
def fit_image_node(img_node, target_w_in: float, max_h_in: float):
    """Set explicit aspect-preserving width/height in inches on a Pandoc Image node."""
    src = img_node["c"][2][0]
    p = src if os.path.isabs(src) else os.path.join(SRC, src)
    w_in = target_w_in
    h_in = None
    if os.path.exists(p):
        pw, ph = Image.open(p).size
        if pw > 0 and ph > 0:
            h_in = w_in * (ph / pw)
            if h_in > max_h_in:
                scale = max_h_in / h_in
                w_in *= scale
                h_in *= scale
    ident, classes, kvs = img_node["c"][0]
    new_kvs = [[k, v] for k, v in kvs if k not in ("width", "height")]
    new_kvs.append(["width", f"{w_in:.3f}in"])
    if h_in is not None:
        new_kvs.append(["height", f"{h_in:.3f}in"])
    img_node["c"][0] = [ident, classes, new_kvs]

def parse_width_frac(img_node, default=0.96) -> float:
    kvs = dict(img_node["c"][0][2])
    w = kvs.get("width", "")
    m = re.match(r"^([0-9.]+)%$", w.strip())
    if m:
        return min(max(float(m.group(1)) / 100.0, 0.35), 0.98)
    return default

def find_first_image(node):
    if isinstance(node, dict):
        if node.get("t") == "Image":
            return node
        for v in node.values():
            got = find_first_image(v)
            if got is not None:
                return got
    elif isinstance(node, list):
        for v in node:
            got = find_first_image(v)
            if got is not None:
                return got
    return None

def styled_div(style_name: str, blocks: list):
    return {"t": "Div", "c": [["", [], [["custom-style", style_name]]], blocks]}

def make_fig_grid_table(cells_blocks: list, ncols: int):
    """Build a Pandoc Table with class 'fig-grid' arranging subfigure cells into rows of ncols."""
    empty_attr = ["", [], []]
    colspecs = [[{"t": "AlignCenter"}, {"t": "ColWidth", "c": round(1.0 / ncols, 4)}] for _ in range(ncols)]
    rows = []
    for i in range(0, len(cells_blocks), ncols):
        chunk = cells_blocks[i:i + ncols]
        while len(chunk) < ncols:
            chunk.append([])
        row_cells = [[empty_attr, {"t": "AlignCenter"}, 1, 1, blk_list] for blk_list in chunk]
        rows.append([empty_attr, row_cells])
    return {
        "t": "Table",
        "c": [
            ["", ["fig-grid"], []],
            [None, []],
            colspecs,
            [empty_attr, []],
            [[empty_attr, 0, [], rows]],
            [empty_attr, []],
        ],
    }

# ---------- rewrite the AST ----------
eq_labels = [m.group(1) for m in re.finditer(r"\\begin\{(?:equation|align)\}.*?\\label\{([^}]*)\}", tex, re.S)]
disp_counter = [0]
def S(s): return {"t": "Str", "c": s}
def img(k):
    p, w, h, dp = img_of[k]
    return {"t": "Image", "c": [["", [], [["width", f"{w:.3f}in"], ["height", f"{h:.3f}in"]]], [], [p, f"eqdp:{dp:.2f}"]]}

def fix_inlines(lst):
    out = []
    for x in lst:
        t = x.get("t")
        if t == "Math":
            mode, s = x["c"][0]["t"], x["c"][1]; k = key_of(mode, s)
            s_clean = clean_math_tex(s)
            if mode == "DisplayMath":
                m_lbl = re.search(r"\\label\{([^}]*)\}", s)
                n = m_lbl.group(1) if m_lbl else (eq_labels[disp_counter[0]] if disp_counter[0] < len(eq_labels) else None)
                disp_counter[0] += 1
                num = labels.get(n, str(disp_counter[0]))
                if NATIVE:
                    tex_body = s_clean if "\\displaystyle" in s_clean else ("\\displaystyle " + s_clean)
                    body_eq = {"t": "Math", "c": [{"t": "InlineMath"}, tex_body]}
                else:
                    body_eq = img(k)
                out.append({"t": "DISPLAY", "c": [body_eq, S("\u2003\u2003(" + num + ")")]})
            else:
                out.append({"t": "Math", "c": [{"t": "InlineMath"}, s_clean]} if NATIVE else img(k))
        elif t == "Cite":
            keys = [c["citationId"] for c in x["c"][0]]
            out.append(S("[" + ",".join(cites.get(kk, "?") for kk in keys) + "]"))
        elif t == "RawInline" and x["c"][0] == "latex":
            m = re.match(r"\\cite\{([^}]*)\}", x["c"][1].strip())
            if m: out.append(S("[" + ",".join(cites.get(kk.strip(), "?") for kk in m.group(1).split(",")) + "]"))
        elif t == "Link":
            attrs = dict(x["c"][0][2])
            if "reference" in attrs:
                num = labels.get(attrs["reference"], "?")
                if attrs.get("reference-type") == "eqref": num = "(" + num + ")"
                out.append(S(num))
            else:
                x["c"][1] = fix_inlines(x["c"][1]); out.append(x)
        else:
            walk(x); out.append(x)
    return out

fig_counter = [0]; tab_counter = [0]
def caption_prefix(cap, prefix):
    blocks = cap[1]
    if blocks and blocks[0]["t"] in ("Plain", "Para"):
        blocks[0]["c"] = [{"t": "Strong", "c": [S(prefix)]}, {"t": "Space"}] + blocks[0]["c"]

def convert_top_figure(fig_node) -> list:
    """Replace a top-level Pandoc Figure with centered, aspect-fitted blocks (grid for subfigures)."""
    ident = fig_node["c"][0][0]
    cap = fig_node["c"][1]
    body_blocks = fig_node["c"][2]
    fig_counter[0] += 1
    walk(cap, 1)
    caption_prefix(cap, "Figure " + labels.get(ident, str(fig_counter[0])) + ".")
    cap_blocks = cap[1] if cap[1] else []

    subs = [bb for bb in body_blocks if isinstance(bb, dict) and bb.get("t") == "Figure"]
    if subs:
        n_sub = len(subs)
        ncols = 3 if n_sub == 3 else 2
        if ncols == 3:
            cell_w, max_h = 1.98, 2.50
        elif n_sub >= 4:
            cell_w, max_h = 3.00, 2.85
        else:
            cell_w, max_h = 3.00, 3.60

        cells = []
        for i, sb in enumerate(subs):
            s_cap = sb["c"][1]
            s_body = sb["c"][2]
            walk(s_cap, 1)
            caption_prefix(s_cap, "(" + chr(97 + i) + ")")
            p_img = find_first_image(s_body)
            cell_blks = []
            if p_img is not None:
                fit_image_node(p_img, cell_w, max_h)
                cell_blks.append(styled_div("Figure Image", [{"t": "Para", "c": [p_img]}]))
            if s_cap[1]:
                cell_blks.append(styled_div("Subfigure Caption", s_cap[1]))
            cells.append(cell_blks)

        out = [make_fig_grid_table(cells, ncols)]
        if cap_blocks:
            out.append(styled_div("Image Caption", cap_blocks))
        return out

    # Single-panel figure
    p_img = find_first_image(body_blocks)
    if p_img is not None:
        frac = parse_width_frac(p_img, 0.96)
        fit_image_node(p_img, min(TEXT_W_IN * frac, 6.15), 6.50)
        out = [styled_div("Figure Image", [{"t": "Para", "c": [p_img]}])]
        if cap_blocks:
            out.append(styled_div("Image Caption", cap_blocks))
        return out

    walk(body_blocks, 1)
    return [fig_node]

def process_block_list(blocks, depth_fig=0):
    out = []
    for b in blocks:
        if isinstance(b, dict) and b.get("t") == "Figure" and depth_fig == 0:
            out.extend(convert_top_figure(b))
        elif isinstance(b, dict) and b.get("t") in ("Para", "Plain"):
            inl = fix_inlines(b["c"]); cur = []
            for x in inl:
                if x.get("t") == "DISPLAY":
                    while cur and cur[-1].get("t") in ("Space", "SoftBreak", "LineBreak"): cur.pop()
                    if cur: out.append({"t": b["t"], "c": cur})
                    out.append(styled_div("Display Equation", [{"t": "Para", "c": x["c"]}]))
                    cur = []
                else:
                    if cur or x.get("t") not in ("Space", "SoftBreak"): cur.append(x)
            if cur: out.append({"t": b["t"], "c": cur})
        else:
            walk(b, depth_fig); out.append(b)
    return out

def walk(x, depth_fig=0):
    if isinstance(x, list):
        if any(isinstance(v, dict) and v.get("t") in ("Para", "Plain", "Figure") for v in x):
            x[:] = process_block_list(x, depth_fig)
        else:
            for v in x: walk(v, depth_fig)
        return
    if not isinstance(x, dict): return
    t = x.get("t")
    if t in ("Emph", "Strong", "SmallCaps", "Underline", "Strikeout", "Superscript", "Subscript"):
        x["c"] = fix_inlines(x["c"]); return
    if t in ("Span", "Quoted"):
        x["c"][1] = fix_inlines(x["c"][1]); return
    if t == "Header":
        x["c"][2] = fix_inlines(x["c"][2])
        if x["c"][1][0] == "app:code":
            x["c"][1][1].append("unnumbered"); x["c"][2] = [S("Appendix"), {"t": "Space"}, S("A."), {"t": "Space"}] + x["c"][2]
        return
    if t == "Table":
        tab_counter[0] += 1
        for part in x["c"][1:]: walk(part, depth_fig)
        caption_prefix(x["c"][1], "Table " + str(tab_counter[0]) + ".")
        return
    for k, v in x.items():
        if k != "t": walk(v, depth_fig)

walk(ast["blocks"])
json.dump(ast, open(os.path.join(WORK, "ast_fixed.json"), "w"))

# ---------- reference document: Times New Roman, A4, figure & caption styles ----------
ref = os.path.join(WORK, "ref.docx")
open(ref, "wb").write(subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"], capture_output=True, check=True).stdout)
import docx
from docx.shared import Pt, RGBColor, Inches
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE

d = docx.Document(ref)
by_name = {st.name: st for st in d.styles}

def set_times(st):
    st.font.name = "Times New Roman"
    rpr = st.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    if rf is None: rf = rpr.makeelement(qn("w:rFonts"), {}); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"): rf.set(qn(a), "Times New Roman")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
    st.font.color.rgb = RGBColor(0, 0, 0)

for st in d.styles:
    try:
        if st.type != 1: continue
        set_times(st)
    except Exception:
        pass

for name, size, bold in [("Normal", 11, None), ("Body Text", 11, None), ("First Paragraph", 11, None), ("Compact", 9, None),
                         ("Title", 17, True), ("Heading 1", 14, True), ("Heading 2", 12, True), ("Heading 3", 11, True),
                         ("Caption", 10, None), ("Table Caption", 10, None), ("Image Caption", 10, None)]:
    st = by_name.get(name)
    if st is not None:
        st.font.size = Pt(size)
        if bold is not None: st.font.bold = bold
        if name.startswith("Heading") or name == "Title": st.font.italic = False

def ensure_para_style(name: str, size_pt: float, align, space_before: float, space_after: float,
                      keep_next: bool = False, keep_together: bool = True):
    st = by_name.get(name)
    if st is None:
        st = d.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        st.base_style = by_name["Normal"]
        by_name[name] = st
    set_times(st)
    st.font.size = Pt(size_pt)
    st.font.italic = False
    pf = st.paragraph_format
    pf.alignment = align
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.keep_with_next = keep_next
    pf.keep_together = keep_together
    return st

ensure_para_style("Display Equation", 11, WD_ALIGN_PARAGRAPH.CENTER, 4, 4)
ensure_para_style("Figure Image", 10, WD_ALIGN_PARAGRAPH.CENTER, 6, 2, keep_next=True, keep_together=True)
ensure_para_style("Subfigure Caption", 9, WD_ALIGN_PARAGRAPH.CENTER, 1, 4, keep_next=True, keep_together=True)
ensure_para_style("Image Caption", 9.5, WD_ALIGN_PARAGRAPH.JUSTIFY, 2, 8, keep_next=False, keep_together=True)

sec = d.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"): setattr(sec, side, Inches(1))
d.save(ref)

FINAL = OUT
OUT = os.path.join(WORK, "out.docx")
pr = subprocess.run(["pandoc", os.path.join(WORK, "ast_fixed.json"), "-f", "json", "-t", "docx", "-o", OUT,
                "--reference-doc", ref, "--number-sections", "--resource-path", SRC], cwd=SRC, capture_output=True, text=True)
if pr.returncode: sys.exit(pr.stderr)
bad_math = [l for l in pr.stderr.splitlines() if "convert TeX math" in l]
if bad_math: print("WARNING: equations pandoc could not convert:", *bad_math[:10], sep="\n  ")
os.remove(os.path.join(SRC, "_pandoc_src.tex"))

# ---------- XML post-processing: equation baseline + borderless figure grids + data tables ----------
zin = zipfile.ZipFile(OUT); xml = zin.read("word/document.xml").decode("utf-8")

def lower(m):
    run = m.group(0)
    t = re.search(r'title="eqdp:([0-9.]+)"', run)
    if not t: return run
    half_pts = int(round(float(t.group(1)) * 2))
    run = run.replace('title="eqdp:' + t.group(1) + '"', 'title=""')
    if half_pts == 0: return run
    pos = '<w:position w:val="-%d" />' % half_pts
    if "<w:rPr>" in run[:200]: return run.replace("<w:rPr>", "<w:rPr>" + pos, 1)
    return run.replace("<w:r>", "<w:r><w:rPr>" + pos + "</w:rPr>", 1)

xml = re.sub(r"<w:r>(?:(?!</w:r>).)*?<w:drawing>.*?</w:drawing>.*?</w:r>", lower, xml, flags=re.S)
xml = xml.replace("<wp:inline>", '<wp:inline distT="0" distB="0" distL="0" distR="0">')

NO_BORDERS = (
    '<w:tblBorders>'
    '<w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
    '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
    '<w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
    '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
    '<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
    '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
    '</w:tblBorders>'
    '<w:tblCellMar>'
    '<w:top w:w="30" w:type="dxa"/><w:left w:w="60" w:type="dxa"/>'
    '<w:bottom w:w="30" w:type="dxa"/><w:right w:w="60" w:type="dxa"/>'
    '</w:tblCellMar>'
)

def fix_tbl(m):
    tb = m.group(0)
    is_fig_grid = ('w:val="FigureImage"' in tb) or ('w:val="SubfigureCaption"' in tb)
    n = len(re.findall(r"<w:gridCol ", tb.split("</w:tblGrid>")[0]))
    if n:
        w = 9029 // n
        head, rest = tb.split("</w:tblGrid>", 1)
        head = re.sub(r'<w:gridCol w:w="\d+" />', '<w:gridCol w:w="%d" />' % w, head)
        tb = head + "</w:tblGrid>" + rest
    if is_fig_grid:
        tb = re.sub(r"<w:tblBorders>.*?</w:tblBorders>", "", tb, flags=re.S)
        tb = re.sub(r"<w:tblCellMar>.*?</w:tblCellMar>", "", tb, flags=re.S)
        tb = tb.replace(
            "</w:tblPr>",
            '<w:jc w:val="center"/><w:tblW w:w="9029" w:type="dxa"/><w:tblLayout w:type="fixed"/>' + NO_BORDERS + "</w:tblPr>",
            1,
        )
        tb = re.sub(r"<w:trPr>", "<w:trPr><w:cantSplit/>", tb)
        tb = re.sub(r"<w:tr>(?!<w:trPr>)", "<w:tr><w:trPr><w:cantSplit/></w:trPr>", tb)
        return tb
    tb = tb.replace('<w:tblW w:type="auto" w:w="0" />', '<w:tblW w:type="pct" w:w="5000" /><w:tblLayout w:type="autofit" />', 1)
    return tb

xml = re.sub(r"<w:tbl>.*?</w:tbl>", fix_tbl, xml, flags=re.S)
tmp = OUT + ".tmp"
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        zout.writestr(item, xml.encode("utf-8") if item.filename == "word/document.xml" else zin.read(item.filename))
zin.close(); os.replace(tmp, OUT)
try:
    shutil.copyfile(OUT, FINAL)
except PermissionError:
    alt = os.path.splitext(FINAL)[0] + "_updated.docx"
    shutil.copyfile(OUT, alt)
    print(f"NOTE: {os.path.basename(FINAL)} is open in another program, so the new version was saved as {os.path.basename(alt)}. "
          "Close the file in Word and it will be overwritten next time.")
    FINAL = alt
OUT = FINAL
print(f"equation mode: {'native Word equations' if NATIVE else 'LaTeX images'}; equations: {len(order)} ({n_new} newly typeset, LaTeX errors: {nerr}); display equations: {disp_counter[0]}; "
      f"figures: {fig_counter[0]}; tables: {tab_counter[0]}; citations resolved from aux: {len(cites)}")
print("wrote", OUT)
