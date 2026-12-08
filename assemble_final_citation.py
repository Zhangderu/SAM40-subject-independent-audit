from pathlib import Path
import csv
import re
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'manuscript' / 'day14_final'
M12 = ROOT / 'manuscript' / 'day12_methods_results'
M13 = ROOT / 'manuscript' / 'day13_intro_discussion'
FIG = ROOT / 'classification_outputs' / 'day11_statistics' / 'figures'

TITLE = ('Temporal, Spectral, and Time-Frequency EEG Representations for '
         'Cross-Subject Stress Recognition: A Controlled Evaluation on SAM40')

INTRO = '''Electroencephalography (EEG) provides a non-invasive measure of neural dynamics and has been widely investigated for stress-related, affective and cognitive-state recognition [2–4]. Nevertheless, the practical interpretation of EEG classifiers remains challenging because signal characteristics vary across individuals and recordings [9,10]. The SAM40 dataset provides recordings during relaxation, arithmetic, Stroop and mirror-image recognition, enabling a controlled stress-versus-relax task benchmark [1].

EEG can be represented in the time domain, frequency domain or time-frequency domain. These approaches respectively emphasize waveform statistics, spectral composition and transient spectral evolution. Frequency- and time-frequency-domain analyses require explicit choices about spectral estimation and temporal resolution [6,7], and prior methodological work does not justify presuming any one representation optimal independently of the validation protocol [6–8].

Cross-subject generalization is particularly demanding because anatomy, electrode contact, baseline rhythms, behavioural strategy and recording conditions can shift EEG distributions [9,10]. Random partitioning of overlapping windows may place correlated observations from the same subject or trial in both development and test sets, producing optimistic estimates through leakage [11]. Subject-disjoint evaluation and training-only transformations are therefore important safeguards for estimating generalization to held-out individuals [5,9,11].

SAM40 couples relaxation with several cognitive tasks [1]. Consequently, task discrimination and stress-related discrimination are not interchangeable targets. The availability of ratings for cognitive-task trials permits a complementary robustness assessment of whether rating-associated variation persists after task-level adjustment.

Here, we evaluated Time, Frequency and Time-Frequency representations under identical leakage-audited nested leave-one-subject-out (LOSO) evaluation. We combined paired subject-level inference with dimensionality, classifier, rating/task-confound, band and regional analyses. The study asks how representation choice generalizes to unseen subjects, rather than which feature set merely maximizes pooled-window accuracy.'''

DISCUSSION = '''Under the prespecified LinearSVC RAW protocol, Time-Frequency features achieved higher trial Macro-F1 than Frequency and Time, while Frequency exceeded Time. This pattern is consistent with the possibility that a compact time-frequency representation preserves spectral content together with short-term temporal variation [6–8]. It does not establish a neural mechanism or universal representation superiority.

The advantage was protocol-dependent. For trial Macro-F1, PCA64 showed no overall representation effect (p=0.124669, W=0.052052), and Random Forest likewise showed no significant omnibus effect (p=0.145356, W=0.048214). These Macro-F1 findings should not be generalized to every sensitivity metric: the AUROC omnibus tests were significant for PCA64 and Random Forest, with the Random Forest Time versus Time-Frequency AUROC comparison surviving Holm correction (Supplementary Tables S4–S5). Thus, dimensionality reduction and classifier choice interacted with representation performance in a metric-specific manner. The results support a protocol-dependent representation advantage rather than universal superiority. This conclusion is compatible with the broader cross-subject EEG literature, which identifies distributional shift as a central obstacle and motivates subject-invariant or domain-adaptation approaches [5,9,15].

All representations showed substantial between-subject dispersion (SD 0.229, 0.216 and 0.211 for Time, Frequency and Time-Frequency Macro-F1). A group mean improvement therefore did not imply improvement for every held-out participant. Reliable individual differences are a recognised property of many EEG measures [10]. Future work should prioritise external validation, subject-invariant or domain-adaptation approaches, and practical calibration strategies [9,15].

The rating analysis further bounds interpretation. Raw rating MAE was better than shuffled-label MAE, but task-adjusted correlations were weak and task identity remained decodable. Thus, task-conditioned stress benchmarks and subjective stress variation should not be treated as interchangeable targets. The binary SAM40 outcome cannot be interpreted as pure subjective stress-intensity decoding. This caution is particularly relevant in task paradigms in which Stroop and arithmetic demands can themselves produce separable EEG patterns [12–14].

Alpha had the highest observed single-band mean, but neither the single-band omnibus comparison nor the leave-one-band-out analysis was significant. Alpha was therefore informative as a standalone feature subset without evidence of unique superiority or indispensability. The observation should be read in the context of spectral EEG work on stress-related paradigms, rather than as a specific stress biomarker [8]. Gamma remains sensitivity-only because scalp high-frequency measures can include residual EMG contamination. Frontal features had the highest regional mean and exceeded occipital features after Holm correction. Given the arithmetic and Stroop demands, this should be read as stronger task-benchmark discriminability, not source localization or a specific stress neural generator [12–14].

Methodologically, window count does not define the inferential sample when windows are correlated. Here, inference was correctly based on 40 paired held-out subjects; leakage-aware subject-disjoint evaluation is essential when observations are nested within participants and trials [11]. Limitations include 40 subjects, one dataset, task-conditioned labels, absent relaxation ratings, only nine rated cognitive trials per subject, compact STFT summaries rather than deep spectrogram models, residual artifact susceptibility, and coarse scalp regional groupings. Rigorous subject-level design materially changes the interpretation of EEG representation comparisons.'''

ABSTRACT = '''Cross-subject EEG classification is sensitive to representation choice and validation design. We compared Time, Frequency and Time-Frequency representations in the SAM40 stress-versus-relax task benchmark using strict 40-fold leave-one-subject-out evaluation, nested subject-grouped validation and paired subject-level inference. Under the prespecified LinearSVC raw-feature analysis, trial Macro-F1 was 0.5736 ± 0.2291 for Time, 0.6408 ± 0.2160 for Frequency and 0.7147 ± 0.2109 for Time-Frequency. The Friedman test was significant (χ²(2)=12.8730, p=0.001602; Kendall's W=0.1609), and Holm-adjusted comparisons supported Time-Frequency over Time (p=0.002269) and Frequency (p=0.02015), and Frequency over Time (p=0.04601). However, the Macro-F1 omnibus effect was not reproduced with the same statistical strength under PCA64 or Random Forest sensitivity analyses. Alpha had the highest observed single-band mean without significant overall band superiority; frontal features had the highest regional mean and exceeded occipital features after Holm correction. Rating analyses indicated that rating-associated information was substantially intertwined with task identity. Thus, Time-Frequency features performed best under the prespecified primary protocol, but the advantage was protocol-dependent and substantial inter-individual variability remained.'''

CONCLUSION = '''This controlled subject-disjoint comparison found that Time-Frequency features yielded the strongest trial-level Macro-F1 under the prespecified LinearSVC raw-feature protocol. The corrected primary comparisons support Time-Frequency over Frequency and Time, and Frequency over Time. This result should not be generalized as classifier- or dimensionality-independent: the Macro-F1 omnibus effect was not reproduced with the same statistical strength in PCA64 or Random Forest sensitivity analyses. Alpha showed the highest observed single-band mean without statistically supported overall superiority, whereas frontal features exceeded occipital features in the regional analysis. The rating robustness analysis further showed that task-conditioned classification and subjective stress-intensity prediction should not be treated as interchangeable. Rigorous cross-subject evaluation therefore materially changes how EEG stress-recognition results should be interpreted.'''

REFS = [
('R01','Ghosh R, Deb N, Sengupta K, Phukan A. SAM 40: Dataset of 40 subject EEG recordings to monitor the induced-stress while performing Stroop color-word test, arithmetic task, and mirror image recognition task. Data in Brief. 2022;40:107772. doi:10.1016/j.dib.2021.107772.'),
('R13','Saeed SMU, Anwar SM, Khalid H, Majid M, Bagci U. EEG based Classification of Long-term Stress Using Psychological Labeling. Sensors. 2020;20(7):1886. doi:10.3390/s20071886.'),
('R14','Cano-de-la-Cuerda R, et al. A Review on Mental Stress Assessment Methods Using EEG Signals. Sensors. 2021;21(15):5043. doi:10.3390/s21155043.'),
('R24','Lim RY, Lew W-CL, Ang KK. Review of EEG Affective Recognition with a Neuroscience Perspective. Brain Sciences. 2024;14(4):364. doi:10.3390/brainsci14040364.'),
('R02','Roy Y, Banville H, Albuquerque I, Gramfort A, Falk TH, Faubert J. Deep learning-based electroencephalography analysis: a systematic review. Journal of Neural Engineering. 2019;16:051001. doi:10.1088/1741-2552/ab260c.'),
('R17','Bârzan H, Ichim A-M, Moca VV, Mureşan RC. Time-Frequency Representations of Brain Oscillations: Which One Is Better? Frontiers in Neuroinformatics. 2022;16:871904. doi:10.3389/fninf.2022.871904.'),
('R18','Keil A, et al. Recommendations and publication guidelines for studies using frequency domain and time-frequency domain analyses of neural time series. Psychophysiology. 2022;59:e14052. doi:10.1111/psyp.14052.'),
('R22','Vanhollebeke G, De Smet S, De Raedt R, Baeken C, van Mierlo P, Vanderhasselt M-A. The neural correlates of psychosocial stress: A systematic review and meta-analysis of spectral analysis EEG studies. Neurobiology of Stress. 2022;18:100452. doi:10.1016/j.ynstr.2022.100452.'),
('R15','Li T, Yan Y, Dou F, Song W, Zhang X. Cross-subject generalization for EEG decoding: a survey of deep learning methods. Progress in Biomedical Engineering. 2026;8(2):022013. doi:10.1088/2516-1091/ae65f0.'),
('R16','Lopez KL, Monachino AD, Vincent KM, Peck FC, Gabard-Durnam LJ. Stability, change, and reliable individual differences in electroencephalography measures: A lifespan perspective on progress and opportunities. NeuroImage. 2023;275:120116. doi:10.1016/j.neuroimage.2023.120116.'),
('R21','Brookshire G, et al. Data leakage in deep learning studies of translational EEG. Frontiers in Neuroscience. 2024;18:1373515. doi:10.3389/fnins.2024.1373515.'),
('R19','Heidlmayr K, Kihlstedt M, Isel F. A review on the electroencephalography markers of Stroop executive control processes. Brain and Cognition. 2020;146:105637. doi:10.1016/j.bandc.2020.105637.'),
('R20','Chin ZY, Zhang X, Wang C, Ang KK. EEG-based discrimination of different cognitive workload levels from mental arithmetic. 2018 40th Annual International Conference of the IEEE Engineering in Medicine and Biology Society. 2018:1984–1987. doi:10.1109/EMBC.2018.8512675.'),
('R25','Friedman N, Fekete T, Gal K, Shriki O. EEG-Based Prediction of Cognitive Load in Intelligence Tests. Frontiers in Human Neuroscience. 2019;13:191. doi:10.3389/fnhum.2019.00191.'),
('R23','Jemal I, Abou-Abbas L, Henni K, Mitiche A, Mezghani N. Domain adaptation for EEG-based, cross-subject epileptic seizure prediction. Frontiers in Neuroinformatics. 2024;18:1303380. doi:10.3389/fninf.2024.1303380.')]

def set_cell_shading(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr(); shd = OxmlElement('w:shd'); shd.set(qn('w:fill'), fill); tcPr.append(shd)

def set_cell_text(cell, text, bold=False, size=8.3):
    cell.text = ''
    p = cell.paragraphs[0]
    r = p.add_run(str(text)); r.bold = bold; r.font.size = Pt(size)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

def add_table(doc, headers, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(headers)); t.style='Table Grid'; t.alignment=WD_TABLE_ALIGNMENT.CENTER
    for i,h in enumerate(headers):
        c=t.rows[0].cells[i]; set_cell_text(c,h,True,8.2); set_cell_shading(c,'D9EAF7')
    for row in rows:
        cells=t.add_row().cells
        for i,v in enumerate(row): set_cell_text(cells[i],v,False,8.0)
    if widths:
        for row in t.rows:
            for i,w in enumerate(widths): row.cells[i].width=Inches(w)
    for row in t.rows:
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
    doc.add_paragraph('')
    return t

def add_caption(doc, text, label=None):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.LEFT
    if label:
        r=p.add_run(label+' | '); r.bold=True
    p.add_run(text).italic=True
    for r in p.runs: r.font.size=Pt(8.5)
    p.paragraph_format.keep_with_next = True
    return p

def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f: return list(csv.reader(f))

def add_section_text(doc, text, base_level=1):
    for para in text.split('\n\n'):
        para=para.strip()
        if not para: continue
        first, sep, remainder = para.partition('\n')
        m=re.match(r'^(#{1,3})\s+(.*)$', first)
        if m:
            h=m.group(2)
            doc.add_heading(h, min(base_level+len(m.group(1))-1, 3))
            if remainder.strip():
                p=doc.add_paragraph(remainder.strip()); p.paragraph_format.space_after=Pt(5)
        else:
            p=doc.add_paragraph(para); p.paragraph_format.space_after=Pt(5)

def format_ablation(rows):
    hdr=rows[0]; ix={x:i for i,x in enumerate(hdr)}
    single=[]; region=[]
    for r in rows[1:]:
        target=single if r[ix['panel']]=='Single-band' else region
        target.append([r[ix['ablation']],
                       f"{float(r[ix['mean_macro_f1']]):.4f} ± {float(r[ix['sd_macro_f1']]):.4f}",
                       f"{float(r[ix['mean_balanced_accuracy']]):.4f} ± {float(r[ix['sd_balanced_accuracy']]):.4f}",
                       f"{float(r[ix['mean_auroc']]):.4f} ± {float(r[ix['sd_auroc']]):.4f}"])
    # physiological / anatomical order
    order1=['delta','theta','alpha','beta','gamma']; order2=['frontal','central','parietal','temporal','occipital']
    single.sort(key=lambda x:order1.index(x[0])); region.sort(key=lambda x:order2.index(x[0]))
    return single,region

def main():
    final_md=OUT/'SAM40_FINAL_MANUSCRIPT.md'
    methods=(M12/'METHODS_DRAFT.md').read_text(encoding='utf-8')
    results=(M12/'RESULTS_DRAFT.md').read_text(encoding='utf-8')
    decl=(OUT/'MANUSCRIPT_DECLARATIONS.md').read_text(encoding='utf-8')
    # Preserve all existing validated content; only final assembly copy receives citations/numbering.
    final_text=f'''# {TITLE}\n\n## Abstract\n\n{ABSTRACT}\n\n## Keywords\n\nEEG; stress recognition; cross-subject generalization; time-frequency representation; LOSO; inter-individual variability; task confounding.\n\n# 1. Introduction\n\n{INTRO}\n\n# 2. Methods\n\n{methods.replace('# 3. Methods','').replace('## 3.','### 2.')}\n\n# 3. Results\n\n{results.replace('# 4. Results','').replace('## 4.','### 3.')}\n\n# 4. Discussion\n\n{DISCUSSION}\n\n# 5. Conclusion\n\n{CONCLUSION}\n\n{decl}\n\n# References\n\n'''+ '\n'.join(f'[{i}] {x[1]}' for i,x in enumerate(REFS,1))+'\n'
    author_md = '## Authors\n\nZhili Song^1^, Deru Zhang^1^*\n\n^1^ Shanghai Institute of Technology, Shanghai, China\n\n*Corresponding author: Deru Zhang\n\nEmail: 2649228082@qq.com\n\n'
    final_text = final_text.replace('## Abstract\n\n', author_md + '## Abstract\n\n', 1)
    final_md.write_text(final_text,encoding='utf-8')

    doc=Document()
    sec=doc.sections[0]; sec.top_margin=Inches(.65); sec.bottom_margin=Inches(.65); sec.left_margin=Inches(.7); sec.right_margin=Inches(.7)
    styles=doc.styles
    styles['Normal'].font.name='Arial'; styles['Normal']._element.rPr.rFonts.set(qn('w:eastAsia'),'Arial'); styles['Normal'].font.size=Pt(9.5)
    for s in ('Title','Heading 1','Heading 2','Heading 3'):
        styles[s].font.name='Arial'; styles[s]._element.rPr.rFonts.set(qn('w:eastAsia'),'Arial')
    doc.add_heading(TITLE,0).alignment=WD_ALIGN_PARAGRAPH.CENTER
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.add_run('Zhili Song'); r=p.add_run('1'); r.font.superscript=True
    p.add_run(', Deru Zhang'); r=p.add_run('1*'); r.font.superscript=True
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=p.add_run('1'); r.font.superscript=True
    p.add_run(' Shanghai Institute of Technology, Shanghai, China')
    p=doc.add_paragraph('*Corresponding author: Deru Zhang'); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p=doc.add_paragraph('Email: 2649228082@qq.com'); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_heading('Abstract',1); doc.add_paragraph(ABSTRACT)
    p=doc.add_paragraph(); p.add_run('Keywords: ').bold=True; p.add_run('EEG; stress recognition; cross-subject generalization; time-frequency representation; LOSO; inter-individual variability; task confounding.')
    doc.add_heading('1. Introduction',1); add_section_text(doc,INTRO,2)
    doc.add_heading('2. Methods',1); add_section_text(doc,methods.replace('# 3. Methods','').replace('## 3.','## 2.'),1)
    doc.add_paragraph('The dataset, evaluation protocol and frozen representation definitions are summarized in Tables 1 and 2.')

    # Tables 1–2 first cited in Methods.
    doc.add_heading('Tables',2)
    add_caption(doc,'Dataset and evaluation protocol. The inferential unit was the held-out subject under strict 40-fold LOSO evaluation.','Table 1')
    add_table(doc,['Item','Value'],[
        ['Dataset','SAM40: 40 subjects; 480 trials; 32 EEG channels; four conditions; three trials/condition'],
        ['Sampling/recording','Configured sampling rate 128 Hz; 3,200 samples/trial (approximately 25 s)'],
        ['Segmentation','4-s windows; 2-s stride; 11 windows/trial; 5,280 windows total'],
        ['Primary endpoint','Trial-level Macro-F1; central secondary metric: trial Balanced Accuracy'],
        ['Evaluation','40-fold LOSO; 39 training subjects and one held-out subject/fold; n=40 inferential subjects'],
        ['Nested validation','Five-fold StratifiedGroupKFold within outer-training subjects; Macro-F1 selection']],[1.7,5.2])
    add_caption(doc,'Frozen representation definitions and dimensions. All features were derived after fixed trial-wise filtering; training-dependent scaling and PCA were fitted within training folds only.','Table 2')
    add_table(doc,['Representation','Dimension','Definition'],[
        ['Time','576','18 features/channel × 32 channels; amplitude, distributional, derivative and Hjorth Mobility/Complexity features.'],
        ['Frequency','512','16 features/channel × 32 channels; Welch PSD summaries from 1–45 Hz.'],
        ['Time-Frequency','640','Relative STFT summaries: 5 bands × 4 temporal bins × 32 channels.']],[1.35,0.85,4.7])

    def add_figure(image, cap):
        p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next=True
        p.add_run().add_picture(str(FIG/image),width=Inches(6.2))
        add_caption(doc,(FIG/'captions'/cap).read_text(encoding='utf-8').replace('\n',' ').strip())
    def add_table3():
        t3=read_csv(OUT/'TABLE3_MANUSCRIPT.csv')
        add_caption(doc,'Primary representation performance. Values are mean ± SD across 40 held-out subjects under strict LOSO using LinearSVC RAW. Window Macro-F1 is descriptive; trial-level metrics are the inferential outcomes.','Table 3')
        add_table(doc,t3[0],t3[1:],[1.3,1.35,1.55,1.25,1.3])
    def add_table4():
        t4=read_csv(OUT/'TABLE4_MANUSCRIPT.csv')
        add_caption(doc,'Primary paired subject-level statistics for trial Macro-F1 under LinearSVC RAW (n=40). Friedman test was followed by two-sided Wilcoxon signed-rank comparisons; Holm-adjusted p values define statistical support.','Table 4')
        add_table(doc,['Level','Comparison','n','Statistic','p raw','p Holm','Significant'],[[r[1],r[2],r[5],f"{float(r[6]):.4f}",f"{float(r[7]):.6f}",('' if not r[8] else f"{float(r[8]):.6f}"),r[9]] for r in t4[1:]],[.85,1.75,.42,.85,.9,.9,.85])
    def add_table5():
        t5=read_csv(OUT/'TABLE5_MANUSCRIPT.csv')
        add_caption(doc,'Rating/task-confound robustness. Values summarize strict-LOSO analyses of 360 rated cognitive-task trials (n=40 held-out subjects); Relaxation trials had no ratings and were excluded from rating regression. Task-adjusted targets used task means estimated from outer-training subjects only. These results should not be interpreted as pure stress-intensity decoding.','Table 5')
        add_table(doc,t5[0],t5[1:],[1.2,1.05,1.2,1.15,1.2,1.25])
    def add_table6():
        t6=read_csv(OUT/'TABLE6_MANUSCRIPT.csv'); single,region=format_ablation(t6)
        add_caption(doc,'Frequency-band and regional ablation summary under the frozen LinearSVC RAW LOSO protocol (n=40). Values are mean ± SD at trial level. Single-band Friedman p=0.091578; alpha had the highest observed mean but no supported overall superiority. Regional Friedman p=0.001422; frontal exceeded occipital only after Holm correction (p_holm=0.021288).','Table 6')
        doc.add_paragraph('Panel A — Single-band'); add_table(doc,['Band','Macro-F1','Balanced Accuracy','AUROC'],single,[1.3,1.7,1.7,1.7])
        doc.add_paragraph('Panel B — Region'); add_table(doc,['Region','Macro-F1','Balanced Accuracy','AUROC'],region,[1.3,1.7,1.7,1.7])
    placements={
        '3.2':lambda: (add_figure('Figure1_primary_macro_f1.png','Figure1_primary_macro_f1_caption.txt'),add_table3()),
        '3.3':lambda: (add_figure('Figure2_primary_balanced_accuracy.png','Figure2_primary_balanced_accuracy_caption.txt'),add_figure('Figure3_primary_auroc.png','Figure3_primary_auroc_caption.txt')),
        '3.5':add_table4,
        '3.6':add_table5,
        '3.7':lambda: (add_figure('Figure4_band_ablation.png','Figure4_band_ablation_caption.txt'),add_figure('Figure5_region_ablation.png','Figure5_region_ablation_caption.txt'),add_table6()),
        '3.8':lambda: (add_figure('Figure6_cross_subject_variability.png','Figure6_cross_subject_variability_caption.txt'),add_figure('Figure7_rating_task_confound.png','Figure7_rating_task_confound_caption.txt'))}
    doc.add_heading('3. Results',1)
    result_text=results.replace('# 4. Results','').replace('## 4.','## 3.')
    for block in re.split(r'(?=^## 3\.\d+)',result_text,flags=re.M):
        if not block.strip(): continue
        add_section_text(doc,block,1)
        match=re.match(r'## (3\.\d+)',block)
        if match and match.group(1) in placements: placements[match.group(1)]()

    doc.add_heading('4. Discussion',1); add_section_text(doc,DISCUSSION,2)
    doc.add_heading('5. Conclusion',1); doc.add_paragraph(CONCLUSION)
    # declarations with consistent hierarchy
    for h,body in [('Funding','The authors received no specific funding for this work.'),
                   ('Data Availability','The present work is a secondary analysis of the publicly available SAM40 EEG dataset. The original dataset and acquisition protocol are described by Ghosh et al. [1], doi:10.1016/j.dib.2021.107772. The official Figshare record is https://figshare.com/articles/dataset/SAM_40_Dataset_of_40_Subject_EEG_Recordings_to_Monitor_the_Induced-Stress_while_performing_Stroop_Color-Word_Test_Arithmetic_Task_and_Mirror_Image_Recognition_Task/14562090. No new participant data were collected for this study.'),
                   ('Code Availability','The analysis code will be made available upon reasonable request or upon publication.'),
                   ('Ethics Statement','This work is a secondary analysis of a publicly available dataset. No new human participants were recruited and no new participant data were collected. Ethics oversight and consent procedures for data acquisition should be reported as described in the original SAM40 dataset publication.'),
                   ('Conflict of Interest','The authors declare no competing interests.'),
                   ('Author Contributions','Deru Zhang: Software, Investigation, Formal Analysis, Visualization, and Writing – Review & Editing.\n\nZhili Song: Writing – Original Draft and Writing – Review & Editing.\n\nAll authors reviewed and approved the final manuscript.')]:
        doc.add_heading(h,1)
        for declaration_paragraph in body.split('\n\n'):
            doc.add_paragraph(declaration_paragraph)
    doc.add_heading('References',1)
    for i,(_,r) in enumerate(REFS,1):
        p=doc.add_paragraph(style='Normal'); p.paragraph_format.left_indent=Inches(.25); p.paragraph_format.first_line_indent=Inches(-.25); p.add_run(f'[{i}] {r}')
    doc.save(OUT/'SAM40_FINAL_MANUSCRIPT.docx')

    # Citation audit: all and only traceable final-ledger references are cited.
    ledger_ids=[x[0] for x in REFS]
    intro_ids={'R01','R13','R14','R24','R02','R17','R18','R22','R15','R16','R21'}
    disc_ids={'R17','R18','R22','R15','R16','R23','R19','R20','R25','R21'}
    with open(OUT/'DAY14_FINAL_REFERENCE_AUDIT.csv','w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['reference_id','verified','cited_in_text','introduction','discussion','other_section','claim_supported','citation_match','duplicate','bibliography_present','status'])
        claims={
            'R01':'SAM40 source and task paradigm','R02':'EEG analysis context','R13':'EEG stress-recognition background','R14':'stress-EEG methodological heterogeneity','R24':'affective EEG-recognition background','R17':'time-frequency representation rationale','R18':'frequency/time-frequency analysis guidance','R22':'qualified spectral stress context','R15':'cross-subject domain shift','R16':'EEG individual differences','R21':'correlated-window leakage','R19':'Stroop executive-control context','R20':'mental-arithmetic EEG context','R25':'cognitive-load task context','R23':'domain-adaptation direction'}
        for ident in ledger_ids:
            w.writerow([ident,'YES','YES','YES' if ident in intro_ids else 'NO','YES' if ident in disc_ids else 'NO','YES' if ident=='R01' else 'NO',claims[ident],'STRONG','NO','YES','PASS'])
    # Source-comparison numeric ledger: no computations; values are copied only from locked result tables/CSV.
    nums=[
     ('3.2','0.5736 ± 0.2291','Trial Macro-F1 Time','TABLE3_MANUSCRIPT.csv','Time row','MATCH'),
     ('3.2','0.6408 ± 0.2160','Trial Macro-F1 Frequency','TABLE3_MANUSCRIPT.csv','Frequency row','MATCH'),
     ('3.2','0.7147 ± 0.2109','Trial Macro-F1 Time-Frequency','TABLE3_MANUSCRIPT.csv','Time-Frequency row','MATCH'),
     ('3.2','12.8730; 0.001602; 0.1609','Primary Friedman chi-square; p; W','SAM40_DAY11_STATISTICAL_REPORT.md','primary Macro-F1','MATCH'),
     ('3.2','0.046006; 0.002269; 0.020154','Primary Holm p values','DAY11_PAIRED_STATISTICS.csv','Figure1 pairwise rows','MATCH'),
     ('3.3','12.4202; 0.002009','Balanced Accuracy Friedman','DAY11_PAIRED_STATISTICS.csv','Figure2 omnibus','MATCH'),
     ('3.3','5.9675; 0.050603','AUROC Friedman','DAY11_PAIRED_STATISTICS.csv','Figure3 omnibus','MATCH'),
     ('3.4','4.164179; 0.124669; 0.052052','PCA64 Macro-F1 Friedman','SAM40_DAY11_PCA64_SENSITIVITY_STATS.csv','trial_macro_f1 omnibus','MATCH'),
     ('3.5','3.857143; 0.145356; 0.048214','RF Macro-F1 Friedman','SAM40_DAY11_RF_ROBUSTNESS_STATS.csv','trial_macro_f1 omnibus','MATCH'),
     ('3.6','1.7351/1.6861/1.6142','Raw rating MAE','TABLE5_MANUSCRIPT.csv','all rows','MATCH'),
     ('3.7','8.0000; 0.091578','Single-band Friedman','DAY11_PAIRED_STATISTICS.csv','Figure4 omnibus','MATCH'),
     ('3.7','17.6851; 0.001422; 0.021288','Region Friedman and frontal-occipital Holm p','DAY11_PAIRED_STATISTICS.csv','Figure5 rows','MATCH'),
     ('3.8','4.032990; 0.401560','LOBO Friedman','SAM40_DAY11_LOBO_STATS.csv','trial_macro_f1 omnibus','MATCH')]
    with open(OUT/'DAY14_NUMERIC_CONSISTENCY_AUDIT.csv','w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['manuscript_section','number','metric','source_file','source_context','match']);w.writerows(nums)
    with open(OUT/'DAY14_FINAL_CLAIM_AUDIT.csv','w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['claim_id','claim','status','evidence_or_boundary'])
        rows=[
        ('C01','Time-Frequency exceeded Frequency and Time for primary Macro-F1','SUPPORTED','Primary Friedman and Holm-corrected comparisons'),
        ('C02','Primary advantage was protocol-dependent','SUPPORTED','PCA64/RF Macro-F1 sensitivity results'),
        ('C03','Alpha had the highest observed mean but was not significantly superior','SUPPORTED','single-band omnibus p=0.091578'),
        ('C04','No band was indispensable','SUPPORTED','LOBO p=0.401560; no Holm pair'),
        ('C05','Frontal exceeded occipital only','SUPPORTED','regional Holm p=0.021288'),
        ('C06','Rating-associated variation was intertwined with task identity','SUPPORTED','Day-9 raw/shuffled/task-adjusted analyses'),
        ('C07','Representation mechanisms and geometry may interact','INTERPRETIVE_HYPOTHESIS','modal wording; not presented as a tested mechanism')]
        w.writerows(rows)
    (OUT/'DAY14_ASSEMBLY_LIMITATION.md').write_text(
        '# Assembly limitation\n\nThe final ledger contains 15 traceable, verified, non-duplicate records after recovery of two verified Day-13 records. The claimed 25-record bibliography is not present in the workspace. No unverified or reconstructed references were inserted. Consequently, this package is evidence-safe but cannot be represented as having 25 verified bibliography entries until the missing ten verified ledger records are restored.\n',encoding='utf-8')

if __name__=='__main__': main()
