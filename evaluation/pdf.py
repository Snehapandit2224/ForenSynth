"""The evaluation as a PDF (fpdf2): headline figures, the summary, the per-round figures and the details a reader
checks first (missing events, wrong orders, rubric checks)."""
from __future__ import annotations

from pathlib import Path


def _fonts():
    for d in (Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu"), Path("/Library/Fonts"),
              Path("/System/Library/Fonts/Supplemental")):
        for reg, bold in (("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"), ("arial.ttf", "arialbd.ttf"), ("Arial.ttf", "Arial Bold.ttf")):
            if (d / reg).exists():
                return str(d / reg), str(d / bold) if (d / bold).exists() else str(d / reg)
    return None, None


def write_pdf(rep: dict, path: Path, figure: str | None = None) -> str:
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    from .report import fmt, headline, summary

    reg, bold = _fonts()
    case = rep["meta"]["case_id"]

    class PDF(FPDF):
        def footer(self):
            self.set_y(-12)
            self.set_font(font, "", 7)
            self.cell(0, 6, f"ForenSynth evaluation - {case} - page {self.page_no()}", align="C")

    pdf = PDF(format="A4")
    if reg:
        pdf.add_font("body", "", reg)
        pdf.add_font("body", "B", bold)
        font = "body"
        clean = lambda t: str(t)
    else:                                   # core font: Latin-1 only
        font = "helvetica"
        clean = lambda t: str(t).replace("—", "-").replace("–", "-").replace("·", "|").replace("≤", "<=") \
            .replace("→", "->").replace("Δ", "d").encode("latin-1", "replace").decode("latin-1")
    pdf.set_auto_page_break(True, 15)
    pdf.add_page()
    w = pdf.w - pdf.l_margin - pdf.r_margin

    def line(text, size=9, style="", h=4.6):
        pdf.set_font(font, style, size)
        pdf.multi_cell(w, h, clean(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    line(f"Evaluation - {case}", 16, "B", 8)
    m = rep["meta"]
    line(f"Kept round {rep['kept_round']} of {len(rep['rounds'])} · {m['case_type']} · ground truth "
         f"{m['ground_truth'].get('key')} · config {m['config_version']} ({m['config_hash']}) · judge {m['judge'] or 'off'} · "
         f"external API calls {m['external_api_calls']} · {m['evaluated_at']}", 8)
    for wtext in m["warnings"]:
        line(f"Note: {wtext}", 8)
    pdf.ln(2)

    line("Main figures (N/A = not measurable for this case, never 0)", 11, "B", 6)
    pdf.set_font(font, "", 9)
    for row in headline(rep):
        pdf.cell(w * 0.7, 5.5, clean(row["metric"]), border="B")
        pdf.cell(w * 0.3, 5.5, clean(fmt(row["value"])), border="B", align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    if figure and Path(figure).is_file():
        pdf.ln(3)
        pdf.image(figure, w=w)
    pdf.add_page()
    for raw in summary(rep).splitlines():
        t = raw.strip()
        if not t or t.startswith("|---"):
            continue
        if t.startswith("# "):
            continue
        if t.startswith("## "):
            pdf.ln(1.5)
            line(t[3:], 11, "B", 6)
        else:
            line(t.replace("|", "  ").replace("**", "").lstrip("> ").strip(), 8.5)

    f = rep["final"]
    details = [("Missing events", f["events"]["lists"]["missing"]),
               ("Incorrect temporal relations",
                [f"{x['a']}-{x['b']}: should be {x['gold']}, system says {x['pred']}" for x in f["temporal"]["incorrect_relations"]]),
               ("Unsupported definite orders",
                [f"{x['a']}-{x['b']}: system says {x['pred']} (ground truth: {x['gold']})" for x in f["temporal"]["unsupported_definite_assertions"]]),
               ("Wrong claim verdicts", [f"{r['claim_id']}: should be {r['gold']}, system {r['pred']}"
                                         for r in f["claims"]["rows"] if r["gold"] != r["pred"]]),
               ("Wrong roles", [f"{r['name']}: should be {r['gold']}, system {r['pred']}"
                                for r in f["roles"].get("rows", []) if r["gold"] != r["pred"]])]
    pdf.add_page()
    line("Details", 13, "B", 7)
    for title, items in details:
        line(f"{title} ({len(items)})", 10, "B", 6)
        line("; ".join(map(str, items[:60])) or "none", 8.5)
        pdf.ln(1)
    if rep.get("rubric"):
        line("Key rubric checks", 10, "B", 6)
        for c in rep["rubric"]["checks"]:
            line(f"{c['check_id']} ({c['method']}, weight {c['weight']}): credit {c['credit']}"
                 f"{' - borderline, needs review' if c['borderline'] else ''}. {c['why']}", 8)
    pdf.output(str(path))
    return str(path)
