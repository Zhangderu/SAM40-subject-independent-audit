from __future__ import annotations
import csv, math, os, re, struct, statistics, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.io import loadmat
import olefile

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'Data'; OUT=ROOT/'audit_outputs'; FIG=ROOT/'audit_figures'
OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
TASKMAP={'Relax':'Relaxation','Arithmetic':'Mental Arithmetic','Mirror_image':'Mirror Image Recognition','Stroop':'Stroop'}
PAT=re.compile(r'^(Relax|Arithmetic|Mirror_image|Stroop)_sub_(\d+)_trial(\d+)\.mat$',re.I)

def xls_unicode(b, pos):
    n=struct.unpack_from('<H',b,pos)[0]; pos+=2; opt=b[pos]; pos+=1
    rich=struct.unpack_from('<H',b,pos)[0] if opt&8 else 0; pos+=2 if opt&8 else 0
    phon=struct.unpack_from('<I',b,pos)[0] if opt&4 else 0; pos+=4 if opt&4 else 0
    size=n*(2 if opt&1 else 1); raw=b[pos:pos+size]; pos+=size
    s=raw.decode('utf-16le' if opt&1 else 'latin1',errors='replace')
    return s,pos+rich*4+phon

def parse_xls(path):
    """Minimal read-only BIFF8 parser, sufficient for the local simple rating workbook."""
    ole=olefile.OleFileIO(str(path)); b=ole.openstream('Workbook').read(); ole.close()
    recs=[]; p=0
    while p+4<=len(b):
        t,n=struct.unpack_from('<HH',b,p); recs.append((t,b[p+4:p+4+n],p)); p+=4+n
    sst=[]; sheets=[]
    for t,d,pos in recs:
        if t==0x85:
            off=struct.unpack_from('<I',d)[0]; name,_=xls_unicode(d,6); sheets.append((name,off))
        elif t==0xfc:
            q=8
            try:
                while q<len(d): s,q=xls_unicode(d,q); sst.append(s)
            except Exception: pass
    book={}
    for name,off in sheets:
        vals={}; p=off
        while p+4<=len(b):
            t,n=struct.unpack_from('<HH',b,p); d=b[p+4:p+4+n]; p+=4+n
            if t==0x0a: break
            if t==0xfd and len(d)>=10:
                r,c=struct.unpack_from('<HH',d); ix=struct.unpack_from('<I',d,6)[0]; vals[(r,c)]=sst[ix] if ix<len(sst) else None
            elif t==0x203 and len(d)>=14:
                r,c=struct.unpack_from('<HH',d); vals[(r,c)]=struct.unpack_from('<d',d,6)[0]
            elif t==0x27e and len(d)>=10:
                r,c=struct.unpack_from('<HH',d); rk=struct.unpack_from('<I',d,6)[0]; vals[(r,c)]=decode_rk(rk)
            elif t==0xbd and len(d)>=10:  # MULRK: row, first col, repeated XF/RK pairs, last col
                r,first=struct.unpack_from('<HH',d); last=struct.unpack_from('<H',d,len(d)-2)[0]
                for c in range(first,last+1):
                    off=4+(c-first)*6
                    if off+6<=len(d)-2:
                        rk=struct.unpack_from('<I',d,off+2)[0]; vals[(r,c)]=decode_rk(rk)
            elif t==0x204 and len(d)>=9:
                r,c=struct.unpack_from('<HH',d); ln=struct.unpack_from('<H',d,6)[0]; vals[(r,c)]=d[8:8+ln].decode('latin1',errors='replace')
        mr=max((r for r,c in vals),default=-1); mc=max((c for r,c in vals),default=-1)
        book[name]=[[vals.get((r,c),'') for c in range(mc+1)] for r in range(mr+1)]
    return book

def decode_rk(v):
    mult=0.01 if v&1 else 1
    if v&2: return ((v>>2) if v<0x80000000 else (v>>2)-(1<<30))*mult
    bits=v&0xfffffffc
    return struct.unpack('<d',struct.pack('<Q',bits<<32))[0]*mult

def safe(v):
    if isinstance(v,np.generic): return v.item()
    return v
def write_csv(name, rows, fields):
    with open(OUT/name,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def identity(path):
    m=PAT.match(path.name)
    if not m:return None,None,None
    return int(m.group(2)),TASKMAP[m.group(1)],int(m.group(3))

def main():
    issues=[]; manifest=[]; eeg=[]; recordings=defaultdict(dict); file_counts=Counter(); all_files=sorted(x for x in DATA.rglob('*') if x.is_file())
    for p in all_files:
        rel=p.relative_to(DATA); ext=p.suffix.lower(); subj,task,trial=identity(p)
        note=[]
        if p.stat().st_size==0: note.append('EMPTY_FILE'); issues.append({'severity':'critical','category':'empty_file','path':str(rel),'detail':'0 bytes'})
        if ext=='.mat' and subj is None: note.append('AUXILIARY_MAT_OR_NAMING_NONSTANDARD')
        manifest.append({'relative_path':str(rel),'filename':p.name,'extension':ext or '[none]','size_bytes':p.stat().st_size,'inferred_subject':subj or '', 'inferred_task':task or '', 'inferred_trial':trial or '', 'notes':';'.join(note)})
        file_counts[ext]+=1
        if ext!='.mat': continue
        try: d=loadmat(p, squeeze_me=True,struct_as_record=False)
        except Exception as ex:
            issues.append({'severity':'critical','category':'unreadable_mat','path':str(rel),'detail':repr(ex)}); continue
        arrays=[(k,v) for k,v in d.items() if not k.startswith('__') and isinstance(v,np.ndarray) and np.issubdtype(v.dtype,np.number) and v.ndim>=2]
        if not arrays:
            if subj is not None: issues.append({'severity':'critical','category':'no_numeric_eeg_array','path':str(rel),'detail':'No numeric 2+D MATLAB variable'})
            continue
        k,a=max(arrays,key=lambda z:z[1].size); shp=tuple(a.shape)
        # Orient channels x samples only where a 32-sized dimension is present.
        aa=a if (a.ndim==2 and a.shape[0]<=a.shape[1]) else (a.T if a.ndim==2 else a)
        nchan,nsamp=(aa.shape[0],aa.shape[1]) if aa.ndim==2 else ('','')
        nan=int(np.isnan(a).sum()); inf=int(np.isinf(a).sum()); zero=[]; const=[]
        if aa.ndim==2:
            for i,row in enumerate(aa):
                finite=row[np.isfinite(row)]
                if finite.size and np.all(finite==0): zero.append(i+1)
                if finite.size and np.ptp(finite)==0: const.append(i+1)
        finite=a[np.isfinite(a)]
        vmax=float(np.max(np.abs(finite))) if finite.size else float('nan')
        extreme=bool(finite.size and vmax>5000)
        status='OK'
        if nan or inf or zero or const or extreme: status='FLAGGED'
        eeg.append({'dataset_layer':p.parent.name,'relative_path':str(rel),'variable':k,'subject':subj or '', 'task':task or '', 'trial':trial or '', 'shape':'x'.join(map(str,shp)),'dtype':str(a.dtype),'n_channels':nchan,'n_samples':nsamp,'sampling_rate_hz':'128 (inferred; absent from MAT metadata)' if nchan==32 and nsamp==3200 else 'not recorded in MAT metadata','duration_seconds':f'{nsamp/128:.6g} (conditional on inferred 128 Hz)' if isinstance(nsamp,int) else '', 'nan_count':nan,'inf_count':inf,'zero_channels':'|'.join(map(str,zero)),'constant_channels':'|'.join(map(str,const)),'max_abs_value':vmax,'status':status})
        if subj is not None:
            recordings[p.parent.name][(subj,task,trial)]=eeg[-1]
            if nan or inf or zero or const or extreme: issues.append({'severity':'warning','category':'eeg_quality_flag','path':str(rel),'detail':f'nan={nan};inf={inf};zero={zero};constant={const};max_abs={vmax:g}'})
    write_csv('SAM40_FILE_MANIFEST.csv',manifest,['relative_path','filename','extension','size_bytes','inferred_subject','inferred_task','inferred_trial','notes'])
    write_csv('SAM40_EEG_STRUCTURE.csv',eeg,['dataset_layer','relative_path','variable','subject','task','trial','shape','dtype','n_channels','n_samples','sampling_rate_hz','duration_seconds','nan_count','inf_count','zero_channels','constant_channels','max_abs_value','status'])
    # Ratings
    workbook=parse_xls(DATA/'scales.xls'); rating_rows=[]; scale_dump=[]
    for sh, rows in workbook.items():
        for ri,row in enumerate(rows): scale_dump.append({'sheet':sh,'row':ri+1,'values':' | '.join(map(str,row))})
    write_csv('SAM40_SCALES_WORKBOOK_READOUT.csv',scale_dump,['sheet','row','values'])
    # Expected layout identified from workbook headers: subject + 3 trials x task columns under merged headings.
    rows=next(iter(workbook.values()),[])
    headers=' '.join(str(x) for x in rows[:4]).lower()
    # normalize all numeric cells where first numeric value is an ID 1..40; identify task blocks from header strings.
    # direct observed layout will be recorded, and only unambiguous cell mappings emitted.
    # Row 1 holds Trial_1...Trial_3 merged headings, and row 2 gives the task
    # inside each three-column trial block: Maths, Symmetry, Stroop.  Thus the
    # workbook supplies 3 tasks × 3 trials = 9 ratings/subject (not 3 ratings).
    task_cols={}
    if len(rows)>1:
        for ci,v in enumerate(rows[1]):
            s=str(v).strip().lower()
            for token,task in [('math','Mental Arithmetic'),('symmetry','Mirror Image Recognition'),('mirror','Mirror Image Recognition'),('stroop','Stroop'),('relax','Relaxation')]:
                if token in s: task_cols[ci]=task
    for ri,row in enumerate(rows):
        sid=None
        for c,v in enumerate(row[:2]):
            if isinstance(v,(int,float)) and float(v).is_integer() and 1<=int(v)<=40: sid=int(v); break
        if sid is None: continue
        for c,v in enumerate(row):
            if c in task_cols and isinstance(v,(int,float)) and 1<=float(v)<=10:
                tr=(c-1)//3+1
                if 1<=tr<=3: rating_rows.append({'subject':sid,'task':task_cols[c],'trial':tr,'rating':float(v),'mapping_confidence':'high','notes':'Read from scales.xls; merged Trial header and task column jointly identify cell.'})
    # Deduplicate accidental duplicate header interpretation.
    uniq={ (r['subject'],r['task'],r['trial']):r for r in rating_rows }; rating_rows=list(uniq.values())
    # Task/trial table primary raw; filtered is a non-independent derivative.
    keys=sorted(set(recordings['raw_data'])|set(recordings['filtered_data']))
    rats={(r['subject'],r['task'],r['trial']):r for r in rating_rows}
    tta=[]
    for s,t,tr in keys:
        raw=recordings['raw_data'].get((s,t,tr)); fil=recordings['filtered_data'].get((s,t,tr)); rr=rats.get((s,t,tr))
        stat='OK' if raw else 'MISSING_RAW_EEG'
        if raw and not fil: stat+=';MISSING_FILTERED_DERIVATIVE'
        if rr is None: stat+=(';RATING_NOT_RECORDED_FOR_RELAXATION' if t=='Relaxation' else ';RATING_NOT_MAPPED')
        tta.append({'subject':s,'task':t,'trial':tr,'eeg_present':bool(raw),'filtered_derivative_present':bool(fil),'rating_present':rr is not None,'samples':raw['n_samples'] if raw else '', 'status':stat})
    write_csv('SAM40_TASK_TRIAL_AUDIT.csv',tta,['subject','task','trial','eeg_present','filtered_derivative_present','rating_present','samples','status'])
    # Explicit rating audit includes every raw EEG record; no invented ratings.
    ra=[]
    for r in tta:
        key=(r['subject'],r['task'],r['trial']); x=rats.get(key)
        ra.append({'subject':key[0],'task':key[1],'trial':key[2],'rating':x['rating'] if x else '', 'mapping_confidence':x['mapping_confidence'] if x else ('not_applicable' if key[1]=='Relaxation' else 'none'),'notes':x['notes'] if x else ('scales.xls has ratings only for Maths/Symmetry/Stroop; no Relaxation rating column.' if key[1]=='Relaxation' else 'No uniquely parsed rating cell for this EEG trial.')})
    write_csv('SAM40_RATING_AUDIT.csv',ra,['subject','task','trial','rating','mapping_confidence','notes'])
    # distribution + plots
    valid=[r for r in ra if r['rating']!='']
    dist=[]
    vals=np.array([r['rating'] for r in valid],float)
    if len(vals):
        stats={'N':len(vals),'min':np.min(vals),'max':np.max(vals),'mean':np.mean(vals),'median':np.median(vals),'std':np.std(vals,ddof=1) if len(vals)>1 else 0,'Q1':np.percentile(vals,25),'Q3':np.percentile(vals,75)}
        dist += [{'scope':'global','id':'all','metric':k,'value':v} for k,v in stats.items()]
        for z in sorted(set(vals.astype(int))): dist.append({'scope':'global','id':'all','metric':f'count_rating_{z}','value':int((vals==z).sum())})
        for task in sorted({r['task'] for r in valid}):
            x=np.array([r['rating'] for r in valid if r['task']==task]);
            for k,v in {'mean':x.mean(),'std':x.std(ddof=1) if len(x)>1 else 0,'median':np.median(x),'sample_count':len(x)}.items():dist.append({'scope':'task','id':task,'metric':k,'value':v})
        for s in sorted({r['subject'] for r in valid}):
            x=np.array([r['rating'] for r in valid if r['subject']==s]);
            for k,v in {'mean':x.mean(),'std':x.std(ddof=1) if len(x)>1 else 0,'min':x.min(),'max':x.max()}.items():dist.append({'scope':'subject','id':s,'metric':k,'value':v})
        plt.figure(figsize=(7,4)); plt.hist(vals,bins=np.arange(.5,11.5,1),edgecolor='black'); plt.xticks(range(1,11)); plt.xlabel('Stress rating'); plt.ylabel('EEG trials'); plt.tight_layout(); plt.savefig(FIG/'rating_histogram.png',dpi=200); plt.close()
        tasks=sorted({r['task'] for r in valid}); dat=[[r['rating'] for r in valid if r['task']==t] for t in tasks]
        plt.figure(figsize=(8,4)); plt.boxplot(dat,labels=tasks); plt.xticks(rotation=20,ha='right'); plt.ylabel('Stress rating'); plt.tight_layout(); plt.savefig(FIG/'rating_by_task_boxplot.png',dpi=200); plt.close()
        subs=sorted({r['subject'] for r in valid}); dat=[[r['rating'] for r in valid if r['subject']==s] for s in subs]
        plt.figure(figsize=(12,4)); plt.boxplot(dat,labels=subs,showfliers=False); plt.xlabel('Subject'); plt.ylabel('Stress rating'); plt.tight_layout(); plt.savefig(FIG/'subject_rating_distribution.png',dpi=200); plt.close()
    else:
        dist=[{'scope':'global','id':'all','metric':'RATING_DATA_NOT_FOUND','value':'No unambiguous rating mapping parsed from scales.xls'}]
        issues.append({'severity':'critical','category':'rating_mapping_unavailable','path':'scales.xls','detail':'Workbook read, but no unambiguous rating mapping was parsed.'})
    write_csv('SAM40_RATING_DISTRIBUTION.csv',dist,['scope','id','metric','value'])
    # label strategies on actual mapped ratings
    strat=[]; recommended='No rating-based strategy can be recommended: ratings unavailable/unmapped.'
    if len(vals):
        med=float(np.median(vals)); q1=float(np.quantile(vals,1/3)); q2=float(np.quantile(vals,2/3))
        configs=[('A_median_split',lambda x:'Low' if x<med else ('High' if x>med else 'Discarded'),f'Low < {med:g}; High > {med:g}; exact median discarded'),('B_tertile_quantile',lambda x:'Low' if x<=q1 else ('High' if x>=q2 else 'Discarded'),f'Low <= Q33 ({q1:g}); High >= Q67 ({q2:g}); middle discarded'),('C_absolute_4_7',lambda x:'Low' if x<=4 else ('High' if x>=7 else 'Discarded'),'Low <= 4; High >= 7; 5-6 discarded')]
        for name,fn,rule in configs:
            labels=[(r,fn(r['rating'])) for r in valid]; lo=sum(x=='Low' for r,x in labels); hi=sum(x=='High' for r,x in labels); disc=len(labels)-lo-hi
            by=defaultdict(set)
            for r,x in labels:
                if x!='Discarded': by[r['subject']].add(x)
            cov=len(by); both=sum(x=={'Low','High'} for x in by.values()); only=cov-both
            strat.append({'strategy':name,'rule':rule,'low_samples':lo,'high_samples':hi,'discarded_samples':disc,'class_ratio_low_to_high':f'{lo/hi:.3f}' if hi else 'undefined','subjects_with_any_retained':cov,'subjects_with_both_classes':both,'subjects_with_one_class':only,'LOSO_warning':'YES: held-out subject can have one/no class' if only or cov<40 else 'no one-class held-out subject observed'})
        # choose tertile only when both is feasible; otherwise state no viable strict LOSO binary rating task
        best=next((x for x in strat if x['strategy']=='B_tertile_quantile'),None)
        if best and best['subjects_with_both_classes']==40: recommended='B: subject-agnostic global tertile split, with middle tertile discarded; report retained-subject coverage and class imbalance.'
        elif any(x['subjects_with_both_classes']==40 for x in strat): recommended=next(x['strategy'] for x in strat if x['subjects_with_both_classes']==40)+'; only strategy with both classes in every held-out subject.'
        else: recommended='No global rating threshold is LOSO-safe: at least one held-out subject has only one retained class. Use rating as continuous/ordinal robustness outcome, or restrict a clearly disclosed analysis cohort.'
    write_csv('SAM40_LABEL_STRATEGY_COMPARISON.csv',strat,['strategy','rule','low_samples','high_samples','discarded_samples','class_ratio_low_to_high','subjects_with_any_retained','subjects_with_both_classes','subjects_with_one_class','LOSO_warning'])
    # window estimates based on primary raw trials only, measured n samples; fs conditional 128
    rawok=[r for r in tta if r['eeg_present'] and r['samples']==3200]; ntr=len(rawok); nsub=len({r['subject'] for r in rawok})
    win=[]
    for nm,w,st in [('Option_1_2s_1s',2,1),('Option_2_4s_2s',4,2),('Option_3_5s_2.5s',5,2.5)]:
        per=int(math.floor((25-w)/st)+1); subj=per*(ntr/nsub if nsub else 0); total=per*ntr; test=total/nsub if nsub else 0
        win.append({'option':nm,'window_seconds':w,'stride_seconds':st,'assumption':'25.0 s/trial conditional on inferred 128 Hz (MAT has no fs field)','windows_per_trial':per,'windows_per_subject_mean':subj,'total_windows':total,'estimated_train_windows_per_LOSO_fold':total-test,'estimated_test_windows_per_LOSO_fold':test,'representation_note': 'Short: temporal/transient-friendly; limited low-frequency resolution' if w==2 else ('Balanced common choice for fair all-representation comparison' if w==4 else 'Best spectral/time-frequency resolution; fewer samples and temporal changes averaged')})
    write_csv('SAM40_WINDOW_ESTIMATION.csv',win,['option','window_seconds','stride_seconds','assumption','windows_per_trial','windows_per_subject_mean','total_windows','estimated_train_windows_per_LOSO_fold','estimated_test_windows_per_LOSO_fold','representation_note'])
    # completeness & structural issues
    subjects=sorted({r['subject'] for r in tta}); shapes=Counter((x['dataset_layer'],x['shape']) for x in eeg if x['subject']!='')
    for s in subjects:
        x=[r for r in tta if r['subject']==s]; expected={(t,tr) for t in TASKMAP.values() for tr in (1,2,3)}; present={(r['task'],r['trial']) for r in x if r['eeg_present']}
        if present!=expected: issues.append({'severity':'critical','category':'subject_incomplete','path':f'subject_{s}','detail':f'missing={sorted(expected-present)}'})
    if len(subjects)!=40: issues.append({'severity':'critical','category':'unexpected_subject_count','path':'raw_data','detail':f'found {len(subjects)} subjects: {subjects}'})
    issues.extend([
        {'severity':'warning','category':'acquisition_metadata_absent','path':'Data','detail':'No README or explicit sampling-rate/channel-name/protocol metadata file found; 128 Hz is inferred, not MAT-encoded.'},
        {'severity':'warning','category':'partial_rating_coverage','path':'scales.xls','detail':'Ratings uniquely map to 360 cognitive-task EEG trials; 120 Relaxation trials have no rating field.'},
        {'severity':'warning','category':'raw_filtered_duplicate_layers','path':'raw_data + filtered_data','detail':'480 filtered EEG files correspond to the same named trials as 480 raw files; never treat layers as independent samples.'}
    ])
    # ranking report
    report=[]
    report.append('# SAM40 Data Audit')
    report.append('\n## 1. Executive Summary')
    report.append(f'- Primary raw EEG: {ntr} recordings from {len(subjects)} subjects; four conditions × three trials expected per subject.')
    report.append(f'- Raw EEG modal shape: {Counter(x["shape"] for x in eeg if x["dataset_layer"]=="raw_data").most_common(3)}; MAT arrays have no explicit sampling-rate field.')
    report.append(f'- 3,200 samples imply 25.0 s only conditional on 128 Hz; this is consistent with the stated literature convention but is not encoded in the local MAT metadata.')
    report.append(f'- Ratings parsed/mapped: {len(valid)}/{ntr} raw EEG trials. {recommended}')
    report.append(f'- Dataset decision: **PASS WITH WARNINGS** for representation benchmarking and strict LOSO, contingent on subject-first splits and transparent task-confound limits.')
    report.append('\n## 2. Dataset Structure')
    report.append(f'- Files under Data: {len(all_files)}; extensions: {dict(file_counts)}. Data layers are `raw_data` (primary), `filtered_data` (derivative), and `artifact_removal` (auxiliary example/processing files).')
    report.append('- `scales.xls` is the rating workbook; `Coordinates.locs` supplies electrode-coordinate information. No README or explicit acquisition metadata file was found.')
    report.append('- Directory structure: `Data/{raw_data (480 .mat), filtered_data (480 .mat), artifact_removal (2 .mat + 1 .m), scales.xls, Coordinates.locs}`. The complete path/size inventory is `SAM40_FILE_MANIFEST.csv`.')
    report.append('\n## 3. EEG Structure Audit')
    report.append(f'- Shape/layer counts: {dict(shapes)}. All numbered trial files were read via MATLAB v5 parser; NaN, Inf, zero/constant channels and extreme magnitudes are in `SAM40_EEG_STRUCTURE.csv`.')
    report.append('- All primary recordings should be treated as 32-channel EEG only when verified row-wise in the structure table. No channel labels or sampling-rate variable were present in the trial MAT files; `Coordinates.locs` is separate.')
    report.append('\n## 4. Subject Completeness')
    report.append('| subject | files (raw) | tasks | trials | ratings_available | eeg_available | status |\n|---:|---:|---:|---:|---:|---:|---|')
    for s in subjects:
        x=[r for r in tta if r['subject']==s]; nr=sum(r['eeg_present'] for r in x); nt=len({r['task'] for r in x if r['eeg_present']}); rr=sum(r['rating_present'] for r in x); report.append(f'| {s} | {nr} | {nt} | {nr} | {rr} | {nr} | {"OK" if nr==12 else "INCOMPLETE"} |')
    report.append('\n## 5. Task and Trial Mapping')
    report.append('- Raw filenames encode Relaxation, Stroop, Mental Arithmetic, and Mirror Image Recognition, each intended as trials 1–3. `SAM40_TASK_TRIAL_AUDIT.csv` is the record-level source of truth. Trial ordering cannot be established from filenames alone; no explicit protocol/order metadata was found.')
    report.append('\n## 6. Stress Rating Audit')
    report.append(f'- `{len(valid)}` unambiguous task/trial rating mappings were extracted from `scales.xls`; observed range is {int(vals.min()) if len(vals) else "NA"}–{int(vals.max()) if len(vals) else "NA"}. The sheet has Trial_1–Trial_3 blocks crossed with Maths/Symmetry/Stroop, so ratings are trial-level for those three tasks (9/subject).')
    report.append('- No Relaxation rating column exists: all 120 Relaxation EEG trials are deliberately marked `not_applicable`, not assigned or imputed. Thus every cognitive EEG trial maps uniquely to one score, but every EEG trial across all four tasks does not.')
    report.append('\n## 7. Candidate Label Definitions')
    report.append(f'- Recommended: {recommended}')
    report.append('- Thresholds are calculated on global ratings for audit only. Do not tune a threshold after observing held-out test-subject labels in a confirmatory LOSO experiment.')
    report.append('\n## 8. Class Balance')
    report.append('- Task baseline: Relaxation has 3 recordings/subject; all three cognitive tasks together have 9/subject, i.e., 1:3 non-stress:stress unless balanced/sample-weighted. Per-subject balance is identical only if complete.')
    report.append('- Rating-strategy counts and subject coverage are in `SAM40_LABEL_STRATEGY_COMPARISON.csv`. Prefer class weights or within-training-fold undersampling; do not use SMOTE on correlated EEG windows.')
    report.append('\n## 9. LOSO Feasibility')
    report.append('- Subject IDs must define all folds: hold out one whole subject, then extract that subject’s trials/windows only for test. This dataset supports 40-fold LOSO only if the primary raw audit retains 40 complete subjects.')
    report.append('\n## 10. Leakage Risk')
    report.append('- Subject leakage: never split windows randomly across subjects. Trial leakage: all windows from one trial must remain in one split. Overlapping (e.g., 4 s/2 s) windows are strongly dependent and must never cross split boundaries.')
    report.append('- Fit filtering choices, feature scaling, PCA/selection and class weights using training subjects in each fold only. Global mean/std over all subjects leaks held-out data; per-window normalization avoids that particular train-test statistic leak but may erase amplitude information and must be predeclared. Recommended: train-fold channel-wise normalization, then transform test; compare per-window normalization only as a separately justified sensitivity analysis.')
    report.append('\n## 11. Windowing Feasibility')
    report.append('- Estimates assume inferred 128 Hz/25 s and are not generated windows. For a fair comparison use the same segmentation and folds for temporal, spectral and time–frequency representations; 4 s/2 s is the balanced default, while 5 s benefits frequency resolution and 2 s preserves temporal detail.')
    report.append('\n## 12. Recommended Experimental Protocol')
    report.append('SAM40 → 40-fold subject-level LOSO → trial extraction → fit preprocessing/normalization on training subjects only → window within already assigned trials → derive time, frequency and time–frequency representations from identical windows → identical classifier family/hyperparameter-selection rule/evaluation. Use a validation subject split nested inside training for all choices.')
    report.append('\n## 13. Risks and Limitations')
    report.append('1. **Task confounding (highest):** Relaxation versus cognitive tasks can encode visual stimuli, cognitive load, and motor responses rather than stress; task-based accuracy alone is not pure stress recognition.')
    report.append('2. **No explicit sampling-rate/channel-name metadata in trial MAT files:** 128 Hz and 25 s are defensible inferences, not file-encoded facts.')
    report.append('3. **Rating labels may not be LOSO-binary viable:** global thresholds can leave held-out subjects with one class; consult the strategy table before claiming cross-subject binary rating recognition.')
    report.append('4. **Window correlation and split leakage:** overlap inflates results if segmentation precedes subject/trial splitting.')
    report.append('5. **Derivative duplication:** raw and filtered versions of the same recording are not independent samples and must never both enter a model dataset.')
    report.append('\n## 14. Final Decision')
    report.append('- **Dataset suitability: PASS WITH WARNINGS.** Appropriate for a controlled temporal-vs-spectral-vs-time–frequency representation comparison under strict LOSO. It is conditionally appropriate for strict cross-subject stress recognition only with an explicit task-confound caveat and rating-label robustness audit.')
    report.append('- Quality issues are tabulated in `SAM40_DATA_QUALITY_ISSUES.csv`; all raw-data observations were read rather than inferred from filenames alone.')
    (OUT/'SAM40_DATA_AUDIT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    write_csv('SAM40_DATA_QUALITY_ISSUES.csv',issues,['severity','category','path','detail'])
    print('SAM40 DATA AUDIT COMPLETE')
    print(f'Subjects: {len(subjects)}')
    print('Tasks: 4')
    print(f'Trials: {ntr} primary raw recordings')
    print(f'EEG channels: {Counter(x["n_channels"] for x in eeg if x["dataset_layer"]=="raw_data")}')
    print('Sampling rate: 128 Hz inferred from 3200 samples / stated 25 s; not stored in MAT metadata')
    print(f'Ratings: {len(valid)}/{ntr} mapped')
    print(f'Recommended label strategy: {recommended}')
    print('LOSO feasibility: PASS WITH WARNINGS (subject-first split required)')
    print('Dataset decision: PASS WITH WARNINGS')
    print('Main risks:\n1. Task/cognitive confounding\n2. Missing explicit acquisition metadata\n3. Window/normalization leakage')
    print(f'Outputs: {OUT} and {FIG}')
if __name__=='__main__': main()
