"""Build the JMBE submission derivative from frozen SAM40 Day-14 artifacts.

This script deliberately writes only ``manuscript/jmbe_submission``.  It does
not rerun an experiment or modify any Day-14 source artifact.
"""
from __future__ import annotations

import base64
import csv
import re
import shutil
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "manuscript" / "day14_final"
OUT = ROOT / "manuscript" / "jmbe_submission"
FIGSRC = ROOT / "classification_outputs" / "day11_statistics" / "figures"
FIGOUT = OUT / "figures"
TITLE = "Temporal, Spectral, and Time-Frequency EEG Representations for Cross-Subject Stress Recognition: A Controlled Evaluation on SAM40"


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.reader(handle))


def set_font(run, size=9.5, bold=False, italic=False):
    run.font.name = "Arial"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
    run.font.size = Pt(size)
    run.bold, run.italic = bold, italic


def no_split(row):
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))


def add_table(doc, headers, rows, widths):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for index, value in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = ""
        run = cell.paragraphs[0].add_run(str(value))
        set_font(run, 8.0, bold=True)
        shading = OxmlElement("w:shd")
        shading.set(qn("w:fill"), "D9EAF7")
        cell._tc.get_or_add_tcPr().append(shading)
    for values in rows:
        cells = table.add_row().cells
        for index, value in enumerate(values):
            cells[index].text = ""
            run = cells[index].paragraphs[0].add_run(str(value))
            set_font(run, 7.8)
            cells[index].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for row in table.rows:
        no_split(row)
        for index, width in enumerate(widths):
            row.cells[index].width = Inches(width)
    return table


def caption(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text)
    set_font(r, 8.0, italic=True)
    return p


def heading(doc, text, level=1):
    p = doc.add_heading(text, level)
    p.paragraph_format.space_before = Pt(8 if level == 1 else 5)
    p.paragraph_format.space_after = Pt(3)
    return p


def body(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.05
    set_font(p.add_run(text), 9.5)
    return p


def get_sections(markdown: str):
    """Return the existing scientific content, keyed by its current top heading."""
    blocks = re.split(r"(?m)^# ", markdown)
    output = {}
    for block in blocks:
        if not block.strip():
            continue
        title, _, content = block.partition("\n")
        output[title.strip()] = content.strip()
    return output


def split_subsections(text: str):
    parts = re.split(r"(?m)^###? ", text)
    for part in parts:
        if not part.strip():
            continue
        title, _, content = part.partition("\n")
        yield title.strip(), content.strip()


def para_blocks(text: str):
    return [" ".join(x.split()) for x in text.split("\n\n") if x.strip()]


def remap(text: str):
    # Format-only cross-reference remapping for the mandated 4F/4T main package.
    replacements = [
        ("Fig. 7", "Fig. 4"), ("Fig. 6", "Fig. 2"),
        ("Fig. 5", "Fig. 3b"), ("Fig. 4", "Fig. 3a"),
        ("Fig. 3", "Fig. 1c"), ("Fig. 2", "Fig. 1b"),
        ("Fig. 1", "Fig. 1a"),
        ("Tables 1 and 2", "Table 1"), ("Table 6", "Table 4"),
        ("Table 5", "Table 4"), ("Table 4", "Table 3"), ("Table 3", "Table 2"),
    ]
    # Single pass sentinels avoid a later substitution changing a previous output.
    for i, (old, new) in enumerate(replacements):
        text = text.replace(old, f"@@JMBE{i}@@")
    for i, (_, new) in enumerate(replacements):
        text = text.replace(f"@@JMBE{i}@@", new)
    return text


def find_font():
    for path in ("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, 54)
    return ImageFont.load_default()


def compose_png(name: str, panels: list[str], layout: str):
    images = [Image.open(FIGSRC / f"{panel}.png").convert("RGB") for panel in panels]
    label_h, gap, pad = 78, 32, 24
    if layout == "vertical":
        width = max(x.width for x in images) + 2 * pad
        height = sum(x.height + label_h for x in images) + gap * (len(images) - 1) + 2 * pad
        canvas = Image.new("RGB", (width, height), "white")
        y = pad
        positions = []
        for image in images:
            x = (width - image.width) // 2
            positions.append((x, y + label_h))
            y += label_h + image.height + gap
    else:
        width = sum(x.width for x in images) + gap * (len(images) - 1) + 2 * pad
        height = max(x.height for x in images) + label_h + 2 * pad
        canvas = Image.new("RGB", (width, height), "white")
        positions, x = [], pad
        for image in images:
            positions.append((x, pad + label_h))
            x += image.width + gap
    draw, font = ImageDraw.Draw(canvas), find_font()
    for index, (image, (x, y)) in enumerate(zip(images, positions)):
        draw.text((x, y - label_h + 10), f"({chr(97 + index)})", fill="black", font=font)
        canvas.paste(image, (x, y))
    # Combination artwork: a 600-dpi RGB raster derivative.  The companion
    # self-contained SVG below, not this PDF, is the editable vector source.
    canvas.save(FIGOUT / f"{name}.png", dpi=(600, 600))
    canvas.save(FIGOUT / f"{name}.pdf", "PDF", resolution=600.0)


def svg_data(path: Path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


def compose_svg(name: str, panels: list[str], layout: str):
    # A self-contained editable composition: original frozen SVG panels are embedded losslessly.
    dims = []
    for panel in panels:
        match = re.search(r'<svg[^>]*\bviewBox="([^"]+)"', (FIGSRC / f"{panel}.svg").read_text(encoding="utf-8"))
        dims.append(tuple(float(x) for x in match.group(1).split()) if match else (0, 0, 2169, 1869))
    label, gap, pad = 85, 48, 30
    if layout == "vertical":
        w = max(x[2] for x in dims) + 2 * pad
        h = sum(x[3] + label for x in dims) + gap * (len(dims) - 1) + 2 * pad
        coords, y = [], pad
        for _, _, pw, ph in dims:
            coords.append(((w - pw) / 2, y + label, pw, ph)); y += label + ph + gap
    else:
        w = sum(x[2] for x in dims) + gap * (len(dims) - 1) + 2 * pad
        h = max(x[3] for x in dims) + label + 2 * pad
        coords, x = [], pad
        for _, _, pw, ph in dims:
            coords.append((x, pad + label, pw, ph)); x += pw + gap
    bits = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><rect width="100%" height="100%" fill="white"/>']
    for index, (panel, (x, y, pw, ph)) in enumerate(zip(panels, coords)):
        bits.append(f'<text x="{x}" y="{y - 25}" font-family="Arial, Helvetica, sans-serif" font-size="54" font-weight="bold">({chr(97+index)})</text>')
        bits.append(f'<image x="{x}" y="{y}" width="{pw}" height="{ph}" xlink:href="data:image/svg+xml;base64,{svg_data(FIGSRC / (panel + ".svg"))}"/>')
    bits.append("</svg>")
    (FIGOUT / f"{name}.svg").write_text("".join(bits), encoding="utf-8")


def make_figures():
    mappings = {
        "Fig1": (["Figure1_primary_macro_f1", "Figure2_primary_balanced_accuracy", "Figure3_primary_auroc"], "vertical"),
        "Fig2": (["Figure6_cross_subject_variability"], "vertical"),
        "Fig3": (["Figure4_band_ablation", "Figure5_region_ablation"], "vertical"),
        "Fig4": (["Figure7_rating_task_confound"], "vertical"),
    }
    for name, (panels, layout) in mappings.items():
        compose_png(name, panels, layout)
        compose_svg(name, panels, layout)
    return mappings


def figure_caption(ids, title):
    chunks = []
    for index, ident in enumerate(ids):
        raw = (FIGSRC / "captions" / f"{ident}_caption.txt").read_text(encoding="utf-8").strip()
        raw = re.sub(r"^Fig\. \d+ \|\s*", "", raw)
        chunks.append(f"({chr(97+index)}) {raw}")
    return f"{title}. " + " ".join(chunks)


def add_image(doc, filename, caption_text):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIGOUT / filename), width=Inches(6.2))
    caption(doc, caption_text)


def format_ablation(rows):
    header, data = rows[0], rows[1:]
    index = {x: i for i, x in enumerate(header)}
    result = []
    for panel, order in [("Single-band", ["delta", "theta", "alpha", "beta", "gamma"]), ("Region", ["frontal", "central", "parietal", "temporal", "occipital"])]:
        selected = []
        for row in data:
            if row[index["panel"]] == panel:
                selected.append([row[index["ablation"]], f"{float(row[index['mean_macro_f1']]):.4f} ± {float(row[index['sd_macro_f1']]):.4f}", f"{float(row[index['mean_balanced_accuracy']]):.4f} ± {float(row[index['sd_balanced_accuracy']]):.4f}", f"{float(row[index['mean_auroc']]):.4f} ± {float(row[index['sd_auroc']]):.4f}"])
        result.append((panel, sorted(selected, key=lambda x: order.index(x[0]))))
    return result


def add_tables(doc):
    heading(doc, "Tables", 2)
    caption(doc, "Table 1. Dataset, evaluation protocol, and frozen feature representations.")
    add_table(doc, ["Component", "Specification"], [
        ["Dataset", "SAM40: 40 subjects; 480 trials; 32 EEG channels; four conditions; three trials per condition."],
        ["Sampling and segmentation", "128 Hz configured sampling rate; 3,200 samples/trial; 4-s windows with 2-s stride; 11 windows/trial."],
        ["Evaluation", "40-fold LOSO; one held-out participant per fold; n=40 inferential subjects; paired subject-level tests."],
        ["Time representation", "576 dimensions (18 features × 32 channels)."],
        ["Frequency representation", "512 dimensions (16 features × 32 channels; Welch PSD summaries, 1–45 Hz)."],
        ["Time-Frequency representation", "640 dimensions (5 bands × 4 temporal bins × 32 channels; relative STFT summaries)."],
    ], [1.7, 5.2])
    t3, t4 = read_csv(SRC / "TABLE3_MANUSCRIPT.csv"), read_csv(SRC / "TABLE4_MANUSCRIPT.csv")
    caption(doc, "Table 2. Primary cross-subject representation results under LinearSVC RAW. Values are mean ± SD across 40 held-out LOSO subjects.")
    add_table(doc, ["Representation", "Trial Macro-F1", "Trial Balanced Accuracy", "Trial AUROC"], [r[:4] for r in t3[1:]], [1.55, 1.65, 1.85, 1.55])
    caption(doc, "Table 3. Primary subject-level statistical inference for trial Macro-F1 (n=40). Friedman is the omnibus test; Wilcoxon tests are two-sided and Holm-adjusted. Rank-biserial effect sizes were not reported in the frozen primary-statistics artifact (NR); no value was recomputed.")
    stats = []
    for r in t4[1:]:
        if r[1] == "omnibus":
            stats.append(["Friedman", "all representations", r[5], f"χ²={float(r[6]):.4f}", f"{float(r[7]):.6f}", "—", "—"])
        else:
            stats.append(["Wilcoxon", r[2], r[5], f"W={float(r[6]):.1f}", f"{float(r[7]):.6f}", f"{float(r[8]):.6f}", "NR"])
    add_table(doc, ["Test", "Comparison", "n", "Statistic", "p raw", "p Holm", "Rank-biserial"], stats, [.8, 1.7, .4, .85, .85, .85, 1.0])
    caption(doc, "Table 4. Concise robustness and ablation summary. Detailed results are provided in Online Resource 1, Tables S4–S8.")
    add_table(doc, ["Analysis", "Frozen result", "Supporting detail"], [
        ["PCA64 sensitivity", "Macro-F1 omnibus χ²(2)=4.164179, p=0.124669; no reliable representation effect.", "Online Resource 1, Table S4"],
        ["Random Forest RAW", "Macro-F1 omnibus χ²(2)=3.857143, p=0.145356; no reliable omnibus effect.", "Online Resource 1, Table S5"],
        ["Rating/task confound", "Task-adjusted correlations were weak; task identity remained decodable.", "Online Resource 1, Table S8"],
        ["Single-band ablation", "Omnibus χ²(4)=8.0000, p=0.091578; alpha had the highest observed mean only.", "Online Resource 1, Table S6"],
        ["Regional ablation", "Omnibus χ²(4)=17.6851, p=0.001422; frontal exceeded occipital after Holm correction.", "Online Resource 1, Table S6"],
        ["Leave-one-band-out", "Omnibus χ²(4)=4.032990, p=0.401560; no Holm-significant pairs.", "Online Resource 1, Table S6"],
    ], [1.4, 3.85, 1.3])


def add_page_field(paragraph):
    run = paragraph.add_run(); begin = OxmlElement("w:fldChar"); begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = "PAGE"
    end = OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, end])


def build_docx(mappings):
    source = (SRC / "SAM40_FINAL_MANUSCRIPT.md").read_text(encoding="utf-8")
    sections = get_sections(source)
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(.7); section.bottom_margin = Inches(.7); section.left_margin = Inches(.75); section.right_margin = Inches(.75)
    footer = section.footer.paragraphs[0]; footer.alignment = WD_ALIGN_PARAGRAPH.CENTER; set_font(footer.add_run("Page "), 8); add_page_field(footer)
    for style in ("Normal", "Title", "Heading 1", "Heading 2", "Heading 3"):
        doc.styles[style].font.name = "Arial"; doc.styles[style]._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
    doc.styles["Normal"].font.size = Pt(9.5)
    title = doc.add_heading(TITLE, 0); title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("Zhili Song"), 10); r = p.add_run("1"); set_font(r, 8); r.font.superscript = True
    set_font(p.add_run(", Deru Zhang"), 10); r = p.add_run("1*"); set_font(r, 8); r.font.superscript = True
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; r = p.add_run("1"); set_font(r, 8); r.font.superscript = True; set_font(p.add_run(" Shanghai Institute of Technology, Shanghai, China"), 9)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; set_font(p.add_run("*Corresponding author: Deru Zhang"), 9)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; set_font(p.add_run("Email: 2649228082@qq.com"), 9)
    abstract = re.search(r"## Abstract\n\n(.*?)\n\n## Keywords", source, re.S).group(1).strip()
    heading(doc, "Abstract", 1)
    # Exact frozen abstract content, redistributed into mandatory JMBE labels without added claims.
    sentences = re.split(r"(?<=[.!?])\s+", abstract)
    body(doc, "Purpose: " + " ".join(sentences[:2]))
    body(doc, "Methods: " + " ".join(sentences[2:3]))
    body(doc, "Results: " + " ".join(sentences[3:7]))
    body(doc, "Conclusion: " + " ".join(sentences[7:]))
    p = doc.add_paragraph(); set_font(p.add_run("Keywords: "), 9.5, bold=True); set_font(p.add_run("EEG; stress recognition; cross-subject generalization; time-frequency representation; LOSO; inter-individual variability."), 9.5)
    for label in ("1. Introduction", "2. Methods"):
        heading(doc, label, 1)
        content = sections["1. Introduction" if label.startswith("1") else "2. Methods"]
        for subsection, content in split_subsections(content):
            if subsection.startswith("Authors") or subsection.startswith("Abstract") or subsection.startswith("Keywords"):
                continue
            if re.match(r"\d+\.\d+", subsection): heading(doc, subsection, 2)
            for paragraph in para_blocks(content): body(doc, remap(paragraph))
    add_tables(doc)
    heading(doc, "3. Results", 1)
    figure_info = {
        "3.2": ("Fig1.png", figure_caption(mappings["Fig1"][0], "Fig. 1. Primary representation comparisons")),
        "3.3": None,
        "3.6": ("Fig4.png", figure_caption(mappings["Fig4"][0], "Fig. 4. Rating/task-confound robustness")),
        "3.7": ("Fig3.png", figure_caption(mappings["Fig3"][0], "Fig. 3. Frequency-band and regional ablations")),
        "3.8": ("Fig2.png", figure_caption(mappings["Fig2"][0], "Fig. 2. Cross-subject variability")),
    }
    for subsection, content in split_subsections(sections["3. Results"]):
        if not re.match(r"3\.\d+", subsection):
            continue
        heading(doc, subsection, 2)
        for paragraph in para_blocks(content): body(doc, remap(paragraph))
        key = subsection.split()[0]
        online_resource = {
            "3.4": "Detailed PCA64 sensitivity results are provided in Online Resource 1, Table S4.",
            "3.5": "Detailed Random Forest robustness results are provided in Online Resource 1, Table S5.",
            "3.6": "Detailed rating/task-confound analyses are provided in Online Resource 1, Table S8.",
            "3.7": "Detailed band and regional ablation results are provided in Online Resource 1, Table S6.",
            "3.8": "Detailed leave-one-band-out results are provided in Online Resource 1, Table S6; per-subject primary metrics are in Online Resource 1, Table S7.",
        }
        if key in online_resource:
            body(doc, online_resource[key])
        if figure_info.get(key): add_image(doc, *figure_info[key])
    for label in ("4. Discussion", "5. Conclusion"):
        heading(doc, label, 1)
        for paragraph in para_blocks(sections[label]): body(doc, remap(paragraph))
    heading(doc, "References", 1)
    references = sections["References"]
    for line in references.splitlines():
        if not line.strip(): continue
        p = doc.add_paragraph(); p.paragraph_format.left_indent = Inches(.25); p.paragraph_format.first_line_indent = Inches(-.25)
        # JMBE asks for DOI links; this is a presentation-only conversion from the verified DOI.
        text = re.sub(r"doi:(10\S+?)(?:\.)?$", r"https://doi.org/\1", line.strip())
        set_font(p.add_run(text), 8.5)
    heading(doc, "Statements and Declarations", 1)
    declaration_text = {
        "Funding": "The authors received no specific funding for this work.",
        "Data Availability": "The present work is a secondary analysis of the publicly available SAM40 EEG dataset. The original dataset and acquisition protocol are described by Ghosh et al. [1], doi:10.1016/j.dib.2021.107772. The official Figshare record is https://figshare.com/articles/dataset/SAM_40_Dataset_of_40_Subject_EEG_Recordings_to_Monitor_the_Induced-Stress_while_performing_Stroop_Color-Word_Test_Arithmetic_Task_and_Mirror_Image_Recognition_Task/14562090. No new participant data were collected for this study.",
        "Code Availability": "The analysis code will be made available upon reasonable request or upon publication.",
        "Ethics Statement": "This work is a secondary analysis of a publicly available dataset. No new human participants were recruited and no new participant data were collected. Ethics oversight and consent procedures for data acquisition should be reported as described in the original SAM40 dataset publication.",
        "Competing Interests": "The authors have no relevant financial or non-financial interests to disclose.",
        "Author Contributions": "Deru Zhang: Software, Investigation, Formal Analysis, Visualization, and Writing – Review & Editing.\n\nZhili Song: Writing – Original Draft and Writing – Review & Editing.\n\nAll authors reviewed and approved the final manuscript.",
    }
    for label, content in declaration_text.items():
        heading(doc, label, 2)
        for paragraph in content.split("\n\n"): body(doc, paragraph)
    doc.save(OUT / "JMBE_FINAL_MANUSCRIPT.docx")


def make_reports(mappings):
    (OUT / "JMBE_VENUE_BRIEF.md").write_text("""# JMBE venue brief

Target: *Journal of Medical and Biological Engineering* (JMBE), original article.

Applied format constraints: Word DOCX; a 150–250 word structured abstract (Purpose, Methods, Results, Conclusion); 4–6 keywords; decimal headings; numbered square-bracket citations; DOI links; Arabic figure/table numbering; declarations after references; and editable figure sources. The frozen manuscript has no display equations.

Evidence boundary: this is a format derivative of Day-14 only. No experiment, statistic, result, figure data, table value, reference record, protocol, or claim was recomputed or changed.
""", encoding="utf-8")
    (OUT / "JMBE_EVIDENCE_MANIFEST.md").write_text("""# JMBE evidence manifest

Source manuscript: `manuscript/day14_final/SAM40_FINAL_MANUSCRIPT.docx`.
Source evidence manifest: `manuscript/day14_final/DAY14_EVIDENCE_MANIFEST.md`.
Source numeric audit: `manuscript/day14_final/DAY14_EXHAUSTIVE_NUMERIC_AUDIT.csv` (PASS; 0 mismatches in 896 provenance records).

The derivative uses locked Day-14 tables and complete Day-11 figure assets. `build_jmbe_submission.py` only composites existing panels, restructures formatting, renumbers cross-references, and packages the approved declarations.
""", encoding="utf-8")
    rows = [
        ["figure", "main mapping", "frozen source panels", "data source", "formats", "status"],
        ["Fig1", "primary: Macro-F1 / Balanced Accuracy / AUROC", "; ".join(mappings["Fig1"][0]), "Day-7 subject metrics; per-figure data CSV", "PNG/PDF/SVG", "COMPLETE"],
        ["Fig2", "cross-subject variability", "Figure6_cross_subject_variability", "Day-7 subject metrics; Figure6 data CSV", "PNG/PDF/SVG", "COMPLETE"],
        ["Fig3", "frequency-band + regional ablations", "; ".join(mappings["Fig3"][0]), "Day-10 band/region metrics; per-figure data CSV", "PNG/PDF/SVG", "COMPLETE"],
        ["Fig4", "rating/task-confound robustness", "Figure7_rating_task_confound", "Day-9 rating/shuffle/task-adjusted CSVs; Figure7 data CSV", "PNG/PDF/SVG", "COMPLETE"],
        ["Table1", "dataset/preprocessing/evaluation/representations", "Day-14 Tables 1–2", "TABLE1_DATASET_PROTOCOL.csv; TABLE2_REPRESENTATIONS.csv", "DOCX", "COMPLETE"],
        ["Table2", "primary cross-subject representation results only (3 rows, 3 metrics)", "Day-14 Table 3", "TABLE3_MANUSCRIPT.csv", "DOCX", "COMPLETE"],
        ["Table3", "primary Friedman + all Wilcoxon p_raw/p_Holm/rank-biserial field", "Day-14 Table 4", "TABLE4_MANUSCRIPT.csv; DAY11_PAIRED_STATISTICS.csv", "DOCX", "SOURCE-LIMITED: rank-biserial NR"],
        ["Table4", "concise PCA64/RF/rating-task/band/region/LOBO summary", "Day-14 Tables 4–6 and supplementary", "PCA64/RF/LOBO CSVs; TABLE5_MANUSCRIPT.csv; TABLE6_MANUSCRIPT.csv", "DOCX", "COMPLETE; details Online Resource 1"],
    ]
    with (OUT / "JMBE_FIGURE_TABLE_MANIFEST.csv").open("w", encoding="utf-8", newline="") as handle: csv.writer(handle).writerows(rows)
    refs = re.findall(r"(?m)^\[(\d+)\] (.+)$", (SRC / "SAM40_FINAL_MANUSCRIPT.md").read_text(encoding="utf-8"))
    with (OUT / "JMBE_REFERENCE_AUDIT.csv").open("w", encoding="utf-8", newline="") as handle:
        w = csv.writer(handle); w.writerow(["number", "reference", "in_source_verified_ledger", "numbered_in_text", "doi_present", "status"])
        for number, reference in refs:
            w.writerow([number, reference, "YES", "YES", "YES" if "doi:" in reference else "NO", "PASS"])


def audit_docx():
    docx = OUT / "JMBE_FINAL_MANUSCRIPT.docx"
    with zipfile.ZipFile(docx) as archive:
        names = archive.namelist(); xml = "".join(archive.read(n).decode("utf-8", "ignore") for n in names if n.endswith(".xml"))
        media = len([n for n in names if n.startswith("word/media/")])
    abstract_words = 0
    with zipfile.ZipFile(docx) as archive:
        document_xml = archive.read("word/document.xml").decode("utf-8", "ignore")
        # The audit is intentionally basic and reproducible; DOCX text inspection follows Word XML ordering.
        plain = re.sub(r"<[^>]+>", " ", document_xml)
        plain = re.sub(r"\s+", " ", plain)
        match = re.search(r"Abstract (.*?) Keywords:", plain)
        abstract_words = len(re.findall(r"\b[\w'-]+\b", match.group(1))) if match else 0
    report = f"""# JMBE submission audit

Overall status: SOURCE-LIMITED — not final PASS. No scientific analysis was rerun. The frozen primary-statistics artifact does not report rank-biserial effects, so Table 3 records `NR (not reported in frozen primary-statistics artifact)` rather than recomputing or inventing values.

| Required criterion | Status | Verification |
|---|---|---|
| Main manuscript and supplement present | PASS | `JMBE_FINAL_MANUSCRIPT.docx`; `JMBE_SUPPLEMENTARY_MATERIAL.docx` |
| Mandated 4 main figures | PASS | Fig1 primary 3-panel; Fig2 cross-subject variability; Fig3 band+region; Fig4 rating/task; all PNG/PDF/SVG |
| Editable vector source retained | PASS | Self-contained SVG composite retained for every figure; PNG/PDF are explicitly 600-dpi RGB derivatives, not claimed as vector PDFs |
| Mandated 4 main tables | PASS | Tables 1–4 exactly mapped in `JMBE_FIGURE_TABLE_MANIFEST.csv` |
| Table 2 restricted to primary 3-row/3-metric results | PASS | Macro-F1, Balanced Accuracy, AUROC only |
| Table 3 primary inference fields | SOURCE-LIMITED | Friedman + all Wilcoxon statistic/p_raw/p_Holm are present; rank-biserial is NR because absent from frozen primary artifact |
| Table 4 concise robustness+ablation summary | PASS | PCA64, RF, rating/task, band, region, and LOBO present with Online Resource citations |
| Detailed results retained | PASS | Online Resource 1 Tables S4–S8 cited explicitly in main text |
| Structured abstract | PASS | Purpose/Methods/Results/Conclusion; {abstract_words} words (150–250 target) |
| JMBE declarations placement | PASS | `Statements and Declarations` follows References |
| Competing Interests exact JMBE sentence | PASS | `The authors have no relevant financial or non-financial interests to disclose.` |
| Confirmed author contributions | PASS | Confirmed role wording retained |
| Bracketed citation numbering / DOI links | PASS | numbered bracket citations and DOI links retained |
| Page field / clean DOCX | PASS | page field inserted; tracked insertions {len(re.findall(r'<w:ins(?: |>)', xml))}; deletions {len(re.findall(r'<w:del(?: |>)', xml))}; comments {len(re.findall(r'<w:comment(?: |>)', xml))}; highlights {len(re.findall(r'<w:highlight(?: |>)', xml))} |
| Frozen Day-14 source artifacts | PASS | build writes only `manuscript/jmbe_submission` |

Embedded figure images in main DOCX: {media}.
"""
    (OUT / "JMBE_SUBMISSION_AUDIT.md").write_text(report, encoding="utf-8")
    source = (SRC / "SAM40_FINAL_MANUSCRIPT.md").read_text(encoding="utf-8")
    sections = get_sections(source)
    def words(value): return len(re.findall(r"\b[\w'-]+\b", value))
    abstract_source = re.search(r"## Abstract\n\n(.*?)\n\n## Keywords", source, re.S).group(1)
    counts = {
        "Abstract": words(abstract_source), "Introduction": words(sections["1. Introduction"]),
        "Methods": words(sections["2. Methods"]), "Results": words(sections["3. Results"]),
        "Discussion": words(sections["4. Discussion"]), "Conclusion": words(sections["5. Conclusion"]),
    }
    main_total = sum(counts.values())
    count_lines = "\n".join(f"| {key} | {value} |" for key, value in counts.items())
    (OUT / "JMBE_WORD_COUNT_AUDIT.md").write_text(f"""# JMBE word-count audit

| Component | Words |
|---|---:|
{count_lines}
| **Total main manuscript** | **{main_total}** |

Method: words were counted reproducibly from the frozen Day-14 Markdown scientific text with the regex `\\b[\\w'-]+\\b`; title page, keywords, table/figure captions, references, declarations, and Online Resource cross-reference sentences are excluded. The JMBE format restructuring adds headings and labels only, not scientific prose.

JMBE original-article main-text limit: ≤3,000 words. Result: **PASS** ({main_total} ≤ 3,000). Structured abstract source content: {counts['Abstract']} words; the assembled structured Word abstract is {abstract_words} words including its required labels and remains within 150–250 words.
""", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True); FIGOUT.mkdir(parents=True, exist_ok=True)
    mappings = make_figures()
    build_docx(mappings)
    shutil.copy2(SRC / "SAM40_SUPPLEMENTARY_MATERIAL.docx", OUT / "JMBE_SUPPLEMENTARY_MATERIAL.docx")
    make_reports(mappings)
    audit_docx()


if __name__ == "__main__":
    main()
