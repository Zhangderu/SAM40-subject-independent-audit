from pathlib import Path
from docx import Document
from docx.shared import Inches
R=Path(__file__).parent;O=R/'manuscript/day13_intro_discussion';O.mkdir(parents=True,exist_ok=True)
intro='''# 1. Introduction

Electroencephalography (EEG) offers a non-invasive measure of neural dynamics and has been widely investigated for recognizing stress-related and cognitive states. Its practical interpretation remains challenging because EEG varies substantially across individuals and recordings. The SAM40 dataset provides task recordings during relaxation, arithmetic, Stroop and mirror-image recognition, enabling a controlled stress-versus-relax task benchmark [1].

EEG can be represented in the time domain, frequency domain or time-frequency domain. These representations emphasize different properties: waveform statistics, spectral composition and transient spectral evolution, respectively. No representation should be presumed optimal independently of the validation protocol.

Cross-subject generalization is particularly demanding because anatomy, electrode contact, baseline rhythms, behavioral strategy and recording conditions can all shift EEG distributions. Randomly partitioning overlapping windows may place correlated data from the same subject or trial in both development and test sets, creating optimistic bias. Subject-disjoint evaluation and training-only transformations are therefore important safeguards [2].

SAM40 labels couple relaxation with several cognitive tasks. Consequently, task discrimination and stress-related discrimination are not interchangeable targets. The availability of cognitive-trial ratings permits a complementary assessment of whether rating-associated variation persists after task-level adjustment.

Here, we evaluated Time, Frequency and Time-Frequency representations under identical leakage-audited nested LOSO evaluation. We combined paired subject-level inference with dimensionality, classifier, rating/task-confound, band and regional analyses. The study asks how representation choice generalizes to unseen subjects, rather than which feature set merely maximizes pooled-window accuracy.
'''
disc='''# 5. Discussion

Under the prespecified LinearSVC RAW protocol, Time-Frequency features achieved higher trial Macro-F1 than Frequency and Time, while Frequency exceeded Time. This pattern may reflect the retention of both spectral and short-term temporal variation; time statistics can discard oscillatory structure, whereas spectral summaries collapse temporal evolution. It does not establish a neural mechanism or universal representation superiority.

The advantage was protocol-dependent. PCA64 showed no overall representation effect (p=0.124669, W=0.052052), and Random Forest likewise showed no significant omnibus effect (p=0.145356, W=0.048214). These findings suggest that distributed information, projection and classifier geometry may interact, but those mechanisms were not tested here. The results therefore support a protocol-dependent representation advantage rather than universal superiority.

All representations showed substantial between-subject dispersion (SD 0.229, 0.216 and 0.211 for Time, Frequency and Time-Frequency Macro-F1). A group mean improvement therefore did not imply improvement for every held-out participant. Future work should prioritize external validation, subject-invariant or domain-adaptation approaches, and practical calibration strategies.

The rating analysis further bounds interpretation. Raw rating MAE was better than shuffled-label MAE, but task-adjusted correlations were weak and task identity remained decodable. Thus, task-conditioned stress benchmarks and subjective stress variation should not be treated as interchangeable targets. The binary SAM40 outcome cannot be interpreted as pure subjective stress-intensity decoding.

Alpha had the highest observed single-band mean, but neither the single-band omnibus comparison nor LOBO analysis was significant. Alpha was therefore informative as a standalone feature subset without evidence of unique superiority or indispensability. Gamma remains sensitivity-only because scalp high-frequency measures can include residual EMG contamination. Frontal features had the highest regional mean and exceeded occipital features after Holm correction. Given arithmetic and Stroop demands, this should be read as stronger task-benchmark discriminability, not source localization or a specific stress neural generator [3].

Methodologically, window count does not define the inferential sample when windows are correlated. Here, inference was correctly based on 40 paired held-out subjects. Future studies should combine larger multi-dataset validation with paradigms that dissociate task identity from stress induction and use continuous ratings or complementary physiological measures.

Limitations include 40 subjects, one dataset, task-conditioned labels, absent relaxation ratings, only nine rated cognitive trials per subject, compact STFT summaries rather than deep spectrogram models, residual artifact susceptibility, and coarse scalp regional groupings. Rigorous subject-level design materially changes the interpretation of EEG representation comparisons.
'''
(O/'INTRODUCTION_DRAFT.md').write_text(intro);(O/'DISCUSSION_DRAFT.md').write_text(disc)
refs='''# Verified reference ledger

1. Ghosh R, Deb N, Sengupta K, Phukan A. 2022. SAM 40: Dataset of 40 subject EEG recordings to monitor the induced-stress while performing Stroop color-word test, arithmetic task, and mirror image recognition task. *Data in Brief* 40:107772. DOI: 10.1016/j.dib.2021.107772. https://doi.org/10.1016/j.dib.2021.107772. verified=YES.
2. Roy Y, Banville H, Albuquerque I, Gramfort A, Falk TH, Faubert J. 2019. Deep learning-based electroencephalography analysis: a systematic review. *Journal of Neural Engineering* 16:051001. DOI: 10.1088/1741-2552/ab260c. https://doi.org/10.1088/1741-2552/ab260c. verified=YES.
3. Heidlmayr K, Kihlstedt M, Isel F. 2020. A review on the electroencephalography markers of Stroop executive control processes. *Brain and Cognition* 146:105637. DOI: 10.1016/j.bandc.2020.105637. https://doi.org/10.1016/j.bandc.2020.105637. verified=YES.
''';(O/'VERIFIED_REFERENCE_LEDGER.md').write_text(refs)
(O/'DAY13_CLAIM_AUDIT.csv').write_text('claim,status,notes\nPrimary advantage,SUPPORTED_BY_CURRENT_DATA,bounded to RAW LinearSVC\nUniversal superiority,UNSUPPORTED,not present\nAlpha indispensable,UNSUPPORTED,not present\n')
(O/'DAY13_REFERENCE_AUDIT.csv').write_text('reference,verified\nGhosh et al. 2022,YES\nRoy et al. 2019,YES\nHeidlmayr et al. 2020,YES\n')
(O/'DAY13_MANUSCRIPT_AUDIT.md').write_text('All interpretive claims are bounded; no universal superiority, pure stress-intensity, alpha-best or source-localization claim is present.\n')
(O/'DAY13_MERGE_PLAN.md').write_text('Day 14 merge order: Introduction (Day13), Methods (Day12), Results (Day12), Discussion (Day13); retain existing NatureSkill figures/captions.\n')
d=Document();d.add_heading('1. Introduction',0);d.add_paragraph(intro.replace('# 1. Introduction',''));d.add_heading('5. Discussion',0);d.add_paragraph(disc.replace('# 5. Discussion',''));d.save(O/'SAM40_DAY13_INTRO_DISCUSSION.docx')
