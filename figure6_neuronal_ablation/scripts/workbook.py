"""Render local CSV results as a review workbook with optional production results."""
import csv,sys,os
from pathlib import Path
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter as col
w=Workbook();cover=w.active;cover.title='Overview'
scope=sys.argv[1] if len(sys.argv)>1 else 'local'
assert scope in ['local','pilot','full']
prod='results/'+scope+'/'
sheets={
'Population summary':'manifests/population','Ranking summary':'ranking_summary','Ranking reliability':'reliability','Independent contrasts':'validation_contrasts','Reliability group':'reliability_group','Neuron distribution':'distribution','Decoder sensitivity':'repeat_sensitivity','Neuronal rankings':'rankings/neurons','Ranking agreement':'agreement','Place-cell enrichment':'enrichment','Enrichment tests':'enrichment_group','Activity controls':'sensitivity_group','Activity associations':'activity','Fisher summaries':'activity_group','Place contrasts':'place','Place tests':'place_tests','Tie sensitivity':'tie_sensitivity','Matching pilot':'pilot_matching','Matching full':'full_matching','Prior Fig 3':'fig3_reference','Estimated GPU time':'cost','Validation checks':'validation','Trial partitions':'manifests/partitions','Planned pilot fits':'manifests/pilot','Ablation means':prod+'animals','Ablation AUC':prod+'auc','Statistical contrasts':prod+'tests','Targeted place-cell ablation':prod+'targeted','Geometry diagnostics':prod+'geometry','Model provenance':prod+'provenance'}
if scope=='full':
    sheets.update({'Validation checks':prod+'validation','Paired differences':prod+'effects','Early effects':prod+'early','Group curves':prod+'plot_group','Example traces':prod+'example_profiles','Place percentiles':prod+'place_percentiles','Activity bins':prod+'activity_bins','Separation':prod+'resolution','Pilot context':'results/pilot/context_check'})
if scope=='pilot':
    sheets.update({'Context by seed':prod+'context_check','Pilot baseline':prod+'baseline_check','Projected time':prod+'cost_projection','Early effects':prod+'early','Pilot effects':prod+'effects'})
navy='16364B';teal='116C70';slate='324F64'
def paint(c,bg,fg='FFFFFF',size=10):
    c.fill=PatternFill('solid',fgColor=bg);c.font=Font(name='Calibri',bold=True,size=size,color=fg)
    c.alignment=Alignment(vertical='center',indent=1)
def value(v):
    if not v:return None
    if v.isdigit() and len(v)>14:return v
    try:return int(v)
    except ValueError:
        try:return float(v)
        except ValueError:return v
def banner(ws,label,desc,last):
    ws.sheet_view.showGridLines=False
    for i,msg in [(1,label),(2,desc)]:
        ws.merge_cells(start_row=i,end_row=i,start_column=1,end_column=last)
        paint(ws.cell(i,1,msg),navy if i==1 else 'E7F1F1','FFFFFF' if i==1 else slate,14 if i==1 else 10)
        ws.row_dimensions[i].height=31 if i==1 else 23
banner(cover,'FIGURE 6     /     Neuronal contributions to task geometry','CA1   •   CSUS5   •   Five rats   •   660 registered neurons   •   '+scope.upper(),4)
for j,width in enumerate([34,18,28,65],1):cover.column_dimensions[col(j)].width=width
for i,msg in enumerate(['Each rat contributes once to group estimates. Fractions and accuracies use a 0–1 scale unless marked otherwise.','Selectivity is observed phase-explained variance minus its within-trial shift null. Decoder scores use individual frames.','Blank place status indicates a masked or unavailable classification. See README.md for definitions, controls and limitations.','Ablation effect tables use percentage points for decoding and Spearman units for geometry. Pilot results are descriptive.'],3):
    cover.merge_cells(start_row=i,end_row=i,start_column=1,end_column=4);cover.cell(i,1,msg).font=Font(color=slate,size=11);cover.row_dimensions[i].height=19
cover.freeze_panes='B9'
for j,h in enumerate(['Worksheet','Records','Stage','Source relative to Figure 6 directory'],1):paint(cover.cell(8,j,h),teal)
for i,(title,path) in enumerate(sheets.items(),9):
    src=Path((path if '/' in path else 'statistics/'+path)+'.csv')
    ws=w.create_sheet(title);ready=src.exists()
    if ready:
        with src.open() as stream:headers,*rows=csv.reader(stream)
    else:
        assert path.startswith(prod)
        headers=['Status'];rows=[]
    last=len(headers)
    banner(ws,title,str(src) if ready else 'Pending MIT model fits. No local test values are included.',max(4,last))
    ws.sheet_properties.tabColor=teal if ready else 'B98632'
    cover.cell(i,1,title).hyperlink="#'"+title+"'!A1";cover.cell(i,1).font=Font(color=teal,bold=True,underline='single')
    cover.cell(i,2,len(rows) if ready else None);cover.cell(i,3,'Available' if ready else 'Pending');cover.cell(i,4,str(src))
    cover.row_dimensions[i].height=19
    for c in cover[i]:
        if i%2:c.fill=PatternFill('solid',fgColor='EDF5F6')
    ws.freeze_panes='B5';ws.row_dimensions[4].height=24
    for j,k in enumerate(headers,1):
        paint(ws.cell(4,j,k.replace('_',' ')),teal)
        ws.column_dimensions[col(j)].width=max(15,len(k)+6,min(55,max([len(q[j-1])+2 for q in rows[:200]]+[0])))
    if not ready:
        ws.column_dimensions['A'].width=66
        if scope=='pilot':ws['A2']='Across-rat tests require all five animals. See Pilot effects for rat 4.'
        continue
    ws.auto_filter.ref='A4:'+col(last)+str(len(rows)+4)
    for ii,row in enumerate(rows,5):
        for jj,raw in enumerate(row,1):
            v=value(raw);c=ws.cell(ii,jj,v)
            if isinstance(v,float):c.number_format='0.0000' if abs(v)>=.001 else '0.00E+00'
            if ii%2==0:c.fill=PatternFill('solid',fgColor='F0F6F7')
            if title=='Validation checks' and jj==3:
                c.alignment=Alignment(wrap_text=True);ws.row_dimensions[ii].height=36
out='Figure6_'+scope+'.xlsx';w.save(out)
test=load_workbook(out,read_only=True)
assert test['Neuronal rankings'].max_row==664 and len(test.sheetnames)==len(sheets)+1
print(out,len(test.sheetnames),'sheets checked')
