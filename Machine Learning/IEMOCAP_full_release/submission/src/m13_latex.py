"""M13: build the LaTeX report folder (latex/) from report/report.md + results.
No numbers are typed here: the body is converted from the generated report.md."""
import re, shutil, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "latex"

PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{calc}
\usepackage{float}
\usepackage{amsmath}
\usepackage[hidelinks]{hyperref}
\usepackage{xcolor}
\usepackage{caption}
\captionsetup{font=small}
\usepackage{etoolbox}
\AtBeginEnvironment{longtable}{\footnotesize}
\setlength{\emergencystretch}{3em}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\providecommand{\pandocbounded}[1]{#1}
\setkeys{Gin}{width=\linewidth,height=0.38\textheight,keepaspectratio}
\title{The Cost of Interpretability in Speech Emotion Recognition on IEMOCAP}
\author{Muhammad Abdullah\\ Connecticut College\\ COM 307 Machine Learning/Data Mining\\ Final Project}
\date{December 2026}
\begin{document}
\maketitle
\tableofcontents
\clearpage
"""
FRONT = r"""
\section*{Project overview and assignment requirements}
\addcontentsline{toc}{section}{Project overview and assignment requirements}

\textbf{Data source and why it was chosen.} The data is the IEMOCAP corpus (Busso et al., 2008, USC SAIL lab, \url{https://sail.usc.edu/iemocap/}): about 12 hours of acted two-person English conversations from 10 actors in 5 sessions, cut into 10,039 utterances that were each rated for emotion by three outside raters. It is hard to access (a licensed download, 38 GB, with labels spread over several file formats and overlapping speech between the two speakers), and it is a standard benchmark for speech emotion recognition. Emotion recognition from voice matters for human-computer interaction, call centres and health applications, where a prediction is only useful if people can trust it, so the question of what accuracy is given up for a model a person can read is a practical one. The raters often disagree, which also lets the project study label noise.

\textbf{Strategy.} The project measures the \emph{cost of interpretability}. Four emotions are predicted (neutral, happy+excited, sad, angry). The same task is solved with readable models (L1 logistic regression limited to 20 features, decision tree limited to 16 leaves) and with black boxes (gradient boosting, random forest, neural network), each on two kinds of features: 88 named acoustic features (eGeMAPS) and learned WavLM speech embeddings. The difference in unweighted average recall (UAR) is the cost. A fixed complexity budget was set before any test result was seen, and every model is tuned only on held-out training data.

\begin{longtable}[]{@{}p{0.27\linewidth}p{0.67\linewidth}@{}}
\toprule\noalign{}
Requirement & Where it is met \\
\midrule\noalign{}
\endhead
\bottomrule\noalign{}
\endlastfoot
Working machine learning implementation & Six algorithms in \texttt{src/m7\_main\_grid.py} (L1 and L2 logistic regression, decision tree, gradient boosting, random forest, MLP) on two feature sets; results in Section 4. \\
Documented, readable code & One script per step (\texttt{src/m0\_env.py} to \texttt{src/m14\_package.py}), shared helpers in \texttt{src/common/}, a log of every decision in \texttt{PROGRESS.md}. \\
Validation & Leave-one-session-out evaluation (no speaker in both train and test), tuning on a separate validation session, bootstrap confidence intervals, shuffled-label, majority and speaker-ID sanity checks, and 12 automated tests (\texttt{tests/}); see Sections 2 and 3. \\
Summary of strategy, data and findings & This document: strategy and data above and in Sections 2 and 3, findings in the Summary and from Section 4 onward. \\
Extra 1: algorithms not used in earlier projects & WavLM learned speech representation and a neural network (MLP). \\
Extra 2: hard-to-access, hard-to-parse data & Licensed audio corpus; labels in several formats; rater votes rebuilt exactly (match rate 1.000); overlapping speech between speakers audited from transcripts and stereo audio. \\
Extra 3: different algorithms compared & Six algorithms on two feature sets (Table 3). \\
Extra 4: testing beyond standard parameters & Complexity-budget sweeps for L1 and trees (Section 4.2), soft versus hard labels (Section 4.3), five overlap and normalisation variants and improvised versus scripted (Section 4.4). \\
Submission contents & Code (\texttt{src/}, \texttt{tests/}), data and features (\texttt{data/}, \texttt{features/}; the licensed audio is not included), results with validation outputs and test-set predictions (\texttt{results/}), write-ups (\texttt{writeup/}); \texttt{README.md} explains how to rerun everything. \\
\end{longtable}

"""
END = "\n\\end{document}\n"

def pandoc(md: str) -> str:
    r = subprocess.run(["pandoc", "-f", "markdown+implicit_figures+pipe_tables", "-t", "latex",
                        "--top-level-division=section", "--shift-heading-level-by=-1", "--wrap=preserve"],
                       input=md, capture_output=True, text=True, check=True)
    return r.stdout

SHORT_DROP = ("### 4.2", "### 4.4", "## 5.")   # sections dropped from the short version

def drop_sections(md):
    parts = re.split(r"(?m)^(?=#{2,3} )", md)
    return "".join(p for p in parts if not p.startswith(SHORT_DROP))

def main(short=False):
    global OUT
    OUT = ROOT / ("latex_short" if short else "latex")
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(exist_ok=True)
    md = (ROOT / "report/report.md").read_text()
    md = re.sub(r"^# .*\n", "", md, count=1)                       # title handled by \maketitle
    if short:
        md = drop_sections(md)
    md = re.sub(r"^\*Generated.*\n", "", md, flags=re.M)
    figs = sorted(set(re.findall(r"\(\.\./figures/([^)]+)\)", md)))
    for f in figs:
        shutil.copy(ROOT / "figures" / f, OUT / "figures" / f)
    for t in (ROOT / "report/tables").glob("*.csv"):
        shutil.copy(t, OUT / "tables" / t.name)
    # figures -> numbered figure environments with captions from alt text
    md = re.sub(r"!\[([^\]]*)\]\(\.\./figures/([^)]+)\)", r"![\1](figures/\2)", md)
    md = re.sub(r"(?m)^(#{2,3}) \d+(\.\d+)?\.? ", r"\1 ", md)   # LaTeX numbers sections itself
    body = pandoc(md)
    body = body.replace("\\section{Summary}\\label{summary}", "\\section*{Summary}\\label{summary}\n\\addcontentsline{toc}{section}{Summary}")
    front = FRONT
    if short:                                    # the short report has no sections 4.2 and 4.4
        front = front.replace(" (Section 4.2)", "").replace(" (Section 4.4)", "")
    body = body.replace("\\section{Question and hypotheses}", front + "\\section{Question and hypotheses}", 1)
    # pandoc emits \pandocbounded{\includegraphics..} and figure envs; force [H]
    body = re.sub(r",alt=\{[^}]*\}", "", body)
    body = body.replace(r"\begin{figure}", r"\begin{figure}[H]")
    body = body.replace(r"\begin{figure}[H][H]", r"\begin{figure}[H]")
    # appendix: interpretability narrative
    story = None if short else ROOT / "results/m11/feature_story.md"
    app = "\n\\clearpage\n\\appendix\n" + ("" if short else "\\section{Interpretable model: full feature story}\n")
    if story and story.exists():
        s = re.sub(r"^# .*\n", "", story.read_text(), count=1); s = re.sub(r"(?m)^## ", "### ", s)
        app += pandoc(s)
    extra = {"m4_agreement_by_class.png": "Rater agreement (Krippendorff alpha) by class.",
             "m7_confusions.png": "Confusion matrices of the four headline models.",
             "m10_impro_vs_script.png": "Improvised versus scripted dialogs.",
             "m11_tree.png": "The budgeted decision tree (eGeMAPS)."}
    app += "\n\\section{Additional figures}\n" if not short else ""
    for f, cap in ({} if short else extra).items():
        if (ROOT / "figures" / f).exists():
            shutil.copy(ROOT / "figures" / f, OUT / "figures" / f)
            app += "\\begin{figure}[H]\\centering\\includegraphics{figures/%s}\\caption{%s}\\end{figure}\n" % (f, cap)
    app += "\n\\section{Reproducibility}\n" + pandoc(
        "Every number in this document is generated by `src/m12_report.py` from files under `results/`; "
        "the LaTeX body is converted from `report/report.md` by `src/m13_latex.py`. "
        "Fixed seeds are 1337, 2024 and 7. The CSV tables behind Tables 1--10 are in `tables/`. "
        "Verification output: `results/m12/verification.json`. "
        "Rebuild with `python src/m12_report.py && python src/m13_latex.py`.")
    (OUT / "main.tex").write_text(PREAMBLE + body + app + END)
    (OUT / "README.md").write_text("Build: `pdflatex main.tex` (twice for the table of contents). "
        "Figures in `figures/`, source CSV tables in `tables/`. Regenerate with `python src/m13_latex.py`.\n")
    print("figures:", len(figs), "->", OUT)

if __name__ == "__main__":
    import sys
    main(short="--short" in sys.argv)
