"""
Build a Word (.docx) copy of main.tex that looks like main.pdf in any viewer:
- equations: --equations native (default) writes editable Microsoft Word equations; --equations image
    typesets every equation with LaTeX and inserts it as a 300-dpi picture that displays in any viewer
    (LibreOffice, Google Docs, the VS Code Office Viewer) but cannot be edited as an equation;
- citations, equation / table / figure / section references are resolved from main.aux,
    exactly as numbered in main.pdf;
- Times New Roman body text, numbered headings, numbered figure and table captions.
Usage:  python build_word.py <folder containing main.tex, main.aux, paper_figures/> <out.docx>
Requires: pandoc, a LaTeX distribution with the preview package (TeX Live or MiKTeX), Python packages
python-docx, pypdf, pillow and either PyMuPDF (pip install pymupdf) or poppler's pdftoppm.
Run pdflatex on main.tex first so main.aux holds the current numbering.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys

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

# ---------- collect maths ----------
snips = {}   # key -> (mode, tex)
def key_of(mode, s): return hashlib.md5((mode + "|" + s).encode()).hexdigest()[:16]
def collect(x):
    if isinstance(x, dict):
        if x.get("t") == "Math":
            mode = x["c"][0]["t"]; s = x["c"][1]
            snips[key_of(mode, s)] = (mode, s)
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
# Cache: each equation picture is stored as eq/<hash>.png with its TeX depth in eq/depths.json,
# so a rebuild only typesets equations that are new or changed since the last run.
cache_file = os.path.join(EQ, "depths.json")
try:
    cache = json.load(open(cache_file))
except Exception:
    cache = {}
todo = [k for k in order if not (k in cache and os.path.exists(os.path.join(EQ, k + ".png")))]
body = []
for k in todo:
    mode, s = snips[k]
    s = re.sub(r"\\label\{[^}]*\}", "", s).replace("\\nonumber", "").replace("\\notag", "")
    s = re.sub(r"\n\s*\n", "\n", s).strip()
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
        import fitz  # PyMuPDF: works on Windows without poppler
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
            eq_node = x if NATIVE else (img(k) if mode != "DisplayMath" else None)
            if mode == "DisplayMath":
                n = eq_labels[disp_counter[0]] if disp_counter[0] < len(eq_labels) else None
                disp_counter[0] += 1
                num = labels.get(n, str(disp_counter[0]))
                body_eq = dict(x, c=[{"t": "InlineMath"}, re.sub(r"\\label\{[^}]*\}", "", s)]) if NATIVE else img(k)
                if NATIVE and "\\displaystyle" not in s:
                    body_eq["c"][1] = "\\displaystyle " + body_eq["c"][1]
                out.append({"t": "DISPLAY", "c": [body_eq, S("\u2003\u2003(" + num + ")")]})
            else:
                out.append(eq_node)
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

def split_display(blocks, depth_fig=0):
    """Para/Plain blocks containing display maths become: text para, centred equation para, text para."""
    out = []
    for b in blocks:
        if isinstance(b, dict) and b.get("t") in ("Para", "Plain"):
            inl = fix_inlines(b["c"]); cur = []
            for x in inl:
                if x.get("t") == "DISPLAY":
                    while cur and cur[-1].get("t") in ("Space", "SoftBreak", "LineBreak"): cur.pop()
                    if cur: out.append({"t": b["t"], "c": cur})
                    out.append({"t": "Div", "c": [["", [], [["custom-style", "Display Equation"]]], [{"t": "Para", "c": x["c"]}]]})
                    cur = []
                else:
                    if cur or x.get("t") not in ("Space", "SoftBreak"): cur.append(x)
            if cur: out.append({"t": b["t"], "c": cur})
        else:
            walk(b, depth_fig); out.append(b)
    return out

def walk(x, depth_fig=0):
    if isinstance(x, list):
        if any(isinstance(v, dict) and v.get("t") in ("Para", "Plain") for v in x):
            x[:] = split_display(x, depth_fig)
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
    if t == "Figure":
        ident = x["c"][0][0]
        walk(x["c"][1], 1); walk(x["c"][2], 1)
        if depth_fig == 0:
            fig_counter[0] += 1
            caption_prefix(x["c"][1], "Figure " + labels.get(ident, str(fig_counter[0])) + ".")
            sub = [bb for bb in x["c"][2] if bb.get("t") == "Figure"]
            for i, bb in enumerate(sub): caption_prefix(bb["c"][1], "(" + chr(97 + i) + ")")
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

# ---------- reference document: Times New Roman, report sizes ----------
ref = os.path.join(WORK, "ref.docx")
open(ref, "wb").write(subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"], capture_output=True, check=True).stdout)
import docx
from docx.shared import Pt, RGBColor, Inches
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
d = docx.Document(ref)
for st in d.styles:
    try:
        if st.type != 1: continue
        st.font.name = "Times New Roman"
        rpr = st.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
        if rf is None: rf = rpr.makeelement(qn("w:rFonts"), {}); rpr.append(rf)
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"): rf.set(qn(a), "Times New Roman")
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
        st.font.color.rgb = RGBColor(0, 0, 0)
    except Exception:
        pass
for name, size, bold in [("Normal", 11, None), ("Body Text", 11, None), ("First Paragraph", 11, None), ("Compact", 9, None),
                         ("Title", 17, True), ("Heading 1", 14, True), ("Heading 2", 12, True), ("Heading 3", 11, True),
                         ("Caption", 10, None), ("Table Caption", 10, None), ("Image Caption", 10, None)]:
    try:
        st = d.styles[name]; st.font.size = Pt(size)
        if bold is not None: st.font.bold = bold
        if name.startswith("Heading") or name == "Title": st.font.italic = False
    except KeyError:
        pass
if "Display Equation" not in [x.name for x in d.styles]:
    es = d.styles.add_style("Display Equation", WD_STYLE_TYPE.PARAGRAPH); es.base_style = d.styles["Normal"]
    es.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    es.paragraph_format.space_before = Pt(4); es.paragraph_format.space_after = Pt(4)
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
import zipfile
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
def fix_tbl(m):
    tb = m.group(0)
    n = len(re.findall(r"<w:gridCol ", tb.split("</w:tblGrid>")[0]))
    if n:
        w = 9029 // n
        head, rest = tb.split("</w:tblGrid>", 1)
        head = re.sub(r'<w:gridCol w:w="\d+" />', '<w:gridCol w:w="%d" />' % w, head)
        tb = head + "</w:tblGrid>" + rest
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
