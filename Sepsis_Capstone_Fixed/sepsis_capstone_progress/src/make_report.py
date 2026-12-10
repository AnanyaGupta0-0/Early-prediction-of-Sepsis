import json, docx, subprocess
r=json.load(open('reports/model_comparison.json'))
H=['Method','AUROC','AUPRC','Hourly recall','Hourly precision','Patients detected','Non-septic patients alerted']
K=['auroc','auprc','recall','precision','patient_sensitivity','patient_false_alert_rate']
rows=[[n]+[f'{v[k]:.3f}' for k in K] for n,v in r['results'].items()]
table='|'+'|'.join(H)+'|\n|'+'---|'*len(H)+'\n'+''.join('|'+'|'.join(x)+'|\n' for x in rows)
x=r['results']['XGBoost']; c=r['cross_hospital']; a=r['iculos_ablation']
notes=[f"Features use current and past hours only (last value, 6-hour statistics and change). ICULOS is removed; adding it back changes AUROC from {a['auroc_without_ICULOS']:.3f} to {a['auroc_with_ICULOS']:.3f}.",
 "Patient-level train, validation and test split. Each threshold allows alarms on at most 10% of validation hours in non-septic patients. This rule replaced a utility-optimised threshold after that one alerted on almost every patient in testing.",
 f"At the full dataset's 7.3% septic-patient share (estimated by reweighting), XGBoost precision is about {x['precision_at_real_prevalence']:.1%} and normalised utility {x['utility_at_real_prevalence']:.2f}.",
 f"Cross-hospital AUROC: train A, test B {c['Train A, test B']['auroc']:.3f}; train B, test A {c['Train B, test A']['auroc']:.3f}. Both hospitals come from the same challenge dataset.",
 "The subset has 2,932 septic patients out of 5,001, the same septic count as the full public set. The selection procedure is undocumented.",
 "Clinical scores are partial: no mental status or PaCO2, and oxygen use is inferred from FiO2.",
 "Not implemented: mortality prediction (no outcome label), LSTM/TCN under this protocol, fusion model, MIMIC-IV/eICU validation, LIME, database and login.",
 "Results are retrospective and not suitable for clinical use."]
md='# Implementation Status and Results\n\n'+table+'\n'+''.join(f'- {n}\n' for n in notes)
open('PROGRESS_REPORT.md','w').write(md)
subprocess.run(['pandoc','PROGRESS_REPORT.md','-o','PROGRESS_REPORT.docx'],check=True)
open('README.md','w').write("# Sepsis early detection (research prototype)\n\n```\npip install -r requirements.txt\npython src/analysis.py\npython src/model_comparison.py\nstreamlit run app.py\n```\n\n"+md)
open('reports/VIVA_DEFENCE_NOTES.md','w').write("# Viva notes\n\n"+md+f"""
## Questions
- Which model? XGBoost, chosen on validation AUPRC (tied closely with Random Forest).
- Is it good? No. It ranks better than the partial clinical scores, but alerts {x['patient_false_alert_rate']:.0%} of non-septic patients at some point.
- Why can hourly false alarms be near 10% but patient alerts much higher? Each patient has many hours, so chances to alarm add up.
- Why drop ICULOS? Length of stay may act as a shortcut for the label.
""")
d=docx.Document('reports/Capstone_Project-I_Report_ORIGINAL.docx')
ref=next(p for p in d.paragraphs if p.text.strip().endswith('References'))
def before(el): ref._p.addprevious(el)
before(d.add_heading('Implementation Status and Results (Capstone-I)',1)._p)
t=d.add_table(rows=1+len(rows),cols=len(H))
if 'Table Grid' in [s.name for s in d.styles]: t.style='Table Grid'
for i,row in enumerate([H]+rows):
    for j,v in enumerate(row):
        t.cell(i,j).text=v
        for run in t.cell(i,j).paragraphs[0].runs: run.font.size=docx.shared.Pt(8)
before(t._tbl)
for n in notes: before(d.add_paragraph('• '+n)._p)
d.save('reports/Capstone_Project-I_Report_UPDATED.docx')
