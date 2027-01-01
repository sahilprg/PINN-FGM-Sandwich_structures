"""
Live report build: keep main.pdf and main.docx in step with main.tex.

  python tools/watch_report.py              # VS Code: rebuilds main.docx whenever main.pdf changes
  python tools/watch_report.py --build-pdf  # terminal only: runs pdflatex x2 on main.tex changes, then main.docx
  add --view to also write main_view.docx (equations as images)
  add --once to build once and exit
"""
import argparse
import glob
import os
import subprocess
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", default="main.tex")
    ap.add_argument("--build-pdf", action="store_true", help="run pdflatex x2 instead of waiting on external PDF build")
    ap.add_argument("--view", action="store_true", help="also build main_view.docx (equations as images)")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=float, default=1.0)
    a = ap.parse_args()

    tex = os.path.abspath(a.tex)
    root = os.path.dirname(tex) or "."
    base = os.path.splitext(tex)[0]
    pdf = base + ".pdf"
    log = base + ".log"
    docx = base + ".docx"
    build_word = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_word.py")
    stamp = lambda: time.strftime("%H:%M:%S")

    def mtime(paths):
        return max((os.path.getmtime(p) for p in paths if os.path.exists(p)), default=0.0)

    def tex_sources():
        return [tex] + glob.glob(os.path.join(root, "paper_figures", "*"))

    def latex_errors():
        if not os.path.exists(log):
            return ["no log file"]
        lines = open(log, encoding="utf-8", errors="ignore").read().splitlines()
        errs = []
        for i, line in enumerate(lines):
            if line.startswith("!") or (".tex:" in line and ": " in line and line.split(":")[1].strip().isdigit()):
                errs.append(" | ".join(x.strip() for x in lines[i:i + 2]))
        return errs

    def run_pdf():
        t0 = time.time()
        for _ in range(2):
            subprocess.run(
                ["pdflatex", "-synctex=1", "-interaction=nonstopmode", "-file-line-error", os.path.basename(tex)],
                cwd=root,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        errs = latex_errors()
        if errs:
            print(f"[{stamp()}] PDF built with {len(errs)} LaTeX error(s) ({time.time() - t0:.0f} s):")
            for err in errs[:5]:
                print("    " + err)
        else:
            print(f"[{stamp()}] PDF updated ({time.time() - t0:.0f} s)")
        return not any("Emergency stop" in e or "Fatal" in e for e in errs)

    def run_word():
        if not os.path.exists(build_word):
            print(f"[{stamp()}] WARNING: {build_word} not found; skipping Word build.")
            return
        t0 = time.time()
        outs = [(docx, [])] + ([(base + "_view.docx", ["--equations", "image"])] if a.view else [])
        for out, extra in outs:
            res = subprocess.run([sys.executable, build_word, root, out] + extra, cwd=root, capture_output=True, text=True)
            if res.returncode:
                print(f"[{stamp()}] Word build failed for {os.path.basename(out)}:\n{res.stderr[-800:]}")
                return
            for note in [l for l in res.stdout.splitlines() if l.startswith(("NOTE", "WARNING"))]:
                print("    " + note)
        print(f"[{stamp()}] Word updated: {', '.join(os.path.basename(o) for o, _ in outs)} ({time.time() - t0:.0f} s)")

    def wait_until_stable(path, quiet=2.5):
        last_m = mtime([path])
        while True:
            time.sleep(0.5)
            now_m = mtime([path])
            if now_m != last_m:
                last_m = now_m
                continue
            if time.time() - now_m >= quiet:
                return

    print(
        f"Watching {'main.tex and paper_figures/' if a.build_pdf else os.path.basename(pdf)} "
        f"-> {os.path.basename(docx)}{' + main_view.docx' if a.view else ''}. Press Ctrl+C to stop."
    )
    if a.build_pdf:
        if run_pdf():
            run_word()
        last = mtime(tex_sources())
    else:
        if os.path.exists(pdf):
            wait_until_stable(pdf)
            run_word()
        last = mtime([pdf])
    if a.once:
        return 0
    try:
        while True:
            time.sleep(a.interval)
            if a.build_pdf:
                now = mtime(tex_sources())
                if now > last:
                    time.sleep(0.5)
                    last = mtime(tex_sources())
                    print(f"[{stamp()}] change detected in main.tex")
                    if run_pdf():
                        run_word()
            else:
                now = mtime([pdf])
                if now > last:
                    wait_until_stable(pdf)
                    last = mtime([pdf])
                    print(f"[{stamp()}] main.pdf rebuilt")
                    run_word()
    except KeyboardInterrupt:
        print("stopped")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
