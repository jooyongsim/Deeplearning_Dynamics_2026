"""Assemble slides/ADL_2026_ImitationRL_Midterm.html from the StepByStep deck's head/tail
(same CSS, chrome and scripts) and the slide markup in snippets/midterm_slides.html.

    python make_midterm_deck.py
    DECK=ADL_2026_ImitationRL_Midterm.html BUILD_DIR=build/ADL_2026_ImitationRL_Midterm bash render_deck.sh export
    BUILD_DIR=build/ADL_2026_ImitationRL_Midterm PPTX_OUT=../slides/ADL_2026_ImitationRL_Midterm.pptx python build_pptx.py
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SLIDES = os.path.join(HERE, "..", "slides")
SRC = os.path.join(SLIDES, "ADL_2026_ImitationRL_StepByStep.html")
OUT = os.path.join(SLIDES, "ADL_2026_ImitationRL_Midterm.html")

src = open(SRC, encoding="utf-8").read()
body = open(os.path.join(HERE, "snippets", "midterm_slides.html"), encoding="utf-8").read()

head_end = src.index("<!-- ====================================================================== 01 -->")
tail_start = src.index("</div></div>\n\n<div id=\"hud\">")
head, tail = src[:head_end], src[tail_start:]

head = head.replace("<title>ADL 2026 · Imitation Learning and RL on PushT — Step by Step</title>",
                    "<title>ADL 2026 · PushT Midterm Exam</title>")
# inline code names inside question text (Consolas so the PPTX export keeps the mono font)
head = head.replace("/* ======================================================================= cover */",
                    "p.def code{font:400 23px/1 var(--font-mono);color:var(--navy-900)}\n"
                    # exam questions: larger type, room between sub-questions; code listing readable
                    ".qs p.def{font-size:var(--type-body-2);line-height:1.32;margin-bottom:24px}\n"
                    ".qs .sub-h,.two .sub-h{font-size:24px;margin-bottom:12px}\n"
                    ".codebox p.code{font-size:20px;line-height:1.4}\n\n"
                    "/* ======================================================================= cover */")

open(OUT, "w", encoding="utf-8", newline="\n").write(head + body + "\n" + tail)
print("wrote", OUT)
