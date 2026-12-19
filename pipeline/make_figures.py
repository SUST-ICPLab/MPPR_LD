"""Paper source data and figures: actual matched cases, no pooled seed replicates."""
from pathlib import Path
import json,string,sys
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation
from audit_panel_alignment import require_matplotlib_panel_alignment
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'paper/figures';DATA=ROOT/'paper/source_data';QA=ROOT/'paper/qa'
for p in [OUT,DATA,QA]:p.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7,'axes.titlesize':8,'axes.labelsize':7,'xtick.labelsize':6,'ytick.labelsize':6,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
COLORS=['#526875','#267C87','#AA6945'];SEEDS=[20260920,20260921]
mapping=json.loads((ROOT/'inputs/CASE_MAPPING_PRIVATE.json').read_text());ids={m['source']:m['case'] for m in mapping}
frames={}
for split in ['tune','audit']:
 for seed in SEEDS:
  for kind in ['PAIRED','GENERATED','PROTECTION']:
   f=pd.read_csv(ROOT/f'evidence/repair19/evaluation_{split}_seed{seed}/{kind}_CASES.csv',dtype={'source':str})
   f.insert(0,'case',f.source.map(ids));assert f.case.notna().all();f=f.drop(columns='source')
   f.to_csv(DATA/f'{kind.lower()}_{split}_{seed}.csv',index=False);frames[split,seed,kind]=f
def label(ax,s):
 ax.text(0,1,s,transform=ax.transAxes+ScaledTranslation(-18/72,8/72,ax.figure.dpi_scale_trans),fontweight='bold',fontsize=8,va='bottom')
def save(fig,name,labels=True):
 fig.canvas.draw()
 require_matplotlib_panel_alignment(fig,json_out=QA/f'{name}.alignment.json',tolerance_pt=1.5,gutter_tolerance_pt=1.5,require_panel_labels=labels,strict=True)
 fig.savefig(OUT/f'{name}.pdf')
 fig.savefig(OUT/f'{name}.svg')
 fig.savefig(OUT/f'{name}.png',dpi=600)
 fig.savefig(OUT/f'{name}.tiff',dpi=600)
 plt.close(fig)
def ratio(kind,metric,seed):
 f=frames['audit',seed,kind];b=f[f.arm=='B0'].set_index('case');c=f[f.arm=='B3_boundary'].set_index('case').loc[b.index]
 return c[metric]/b[metric].clip(lower=1e-8)
def seed_points(ax,series,ylabel,title):
 for j,v in enumerate(series):
  jitter=np.linspace(-.11,.11,len(v));ax.scatter(j+jitter,v,s=13,c=COLORS[j+1],marker=['o','s'][j],zorder=3)
  ax.plot([j-.19,j+.19],[np.median(v)]*2,c='black',lw=1.4)
 ax.axhline(1,c='#999999',lw=.7,ls='--');ax.set_xticks([0,1],['Seed 20260920','Seed 20260921']);ax.set_xlim(-.5,1.5);ax.set_ylabel(ylabel);ax.set_title(title,pad=13)
fig,axs=plt.subplots(1,3,figsize=(7.204724,2.874016));fig.subplots_adjust(left=.08,right=.98,bottom=.24,top=.79,wspace=.55)
f=frames['audit',20260920,'PAIRED'];pivot=f.pivot(index='case',columns='arm',values='boundary_l1');arms=['B0','B1_original','B3_boundary']
for _,row in pivot.iterrows():axs[0].plot(range(3),row[arms],color='#b9c3c8',lw=.65,zorder=1)
for j,arm in enumerate(arms):axs[0].scatter(np.full(12,j),pivot[arm],s=12,c=COLORS[j],zorder=3)
axs[0].set_xticks(range(3),['Baseline','Control','Repair19']);axs[0].set_ylabel('Paired boundary L1');axs[0].set_title('Boundary fidelity',pad=13)
seed_points(axs[1],[ratio('GENERATED','independent_asd_vox',s) for s in SEEDS],'ASD / baseline','Transfer to generation')
seed_points(axs[2],[ratio('PAIRED','global_l1',s) for s in SEEDS],'Global L1 / baseline','Global fidelity')
for ax,l in zip(axs,'abc'):label(ax,l)
save(fig,'Figure1_quality')
if '--only-quality' in sys.argv:sys.exit(0)

div=pd.read_csv(ROOT/'exports/DIVERSITY_CASES.csv');div.to_csv(DATA/'diversity_all56_primary.csv',index=False);v=div[div.adaptation_split=='audit'].set_index('case');assert len(v)==12
fig,axs=plt.subplots(1,2,figsize=(7.204724,2.992126));fig.subplots_adjust(left=.1,right=.98,bottom=.25,top=.79,wspace=.4)
for _,r in v.iterrows():axs[0].plot([0,1],[r.whole_ratio,r.band_ratio],c='#c6cdd0',lw=.8)
for j,k in enumerate(['whole_ratio','band_ratio']):axs[0].scatter(np.full(12,j),v[k],c=COLORS[j+1],s=17,zorder=3)
axs[0].axhline(1,c='#999999',ls='--',lw=.7);axs[0].set_xticks([0,1],['Whole image','Editable boundary band']);axs[0].set_ylabel('Two-variant diversity / baseline');axs[0].set_title('Preservation has a local cost',pad=13);axs[0].set_ylim(.75,1.03)
for j,s in enumerate(SEEDS):
 for k,metric in enumerate(['condition_lesion_delta','condition_outside_delta']):
  r=ratio('GENERATED',metric,s);x=k+(j-.5)*.23+np.linspace(-.045,.045,len(r));axs[1].scatter(x,r,c=COLORS[j+1],marker=['o','s'][j],s=15,label=f'Seed {s}' if k==0 else None,zorder=3)
axs[1].axhline(1,c='#999999',ls='--',lw=.7);axs[1].set_xticks([0,1],['Protected lesion','Outside lesion']);axs[1].set_ylabel('Condition response / baseline');axs[1].set_title('Lesion response stays unchanged',pad=13);axs[1].set_ylim(.95,1.02);axs[1].legend(loc='lower left',fontsize=6)
for ax,l in zip(axs,'ab'):label(ax,l)
save(fig,'Figure2_tradeoff')

selection=ratio('PAIRED','boundary_l1',20260920);case=sorted(selection.index,key=lambda c:(abs(selection[c]-selection.median()),c))[0]
m=next(m for m in mapping if m['case']==case);z=np.load(ROOT/m['condition_path']);lesion=z['lesion'][0];plane=int(np.argmax(lesion.sum(axis=(0,1))))
def volume(model,case,name):return nib.load(str(ROOT/'exports'/model/case/f'{name}.nii.gz')).get_fdata(dtype=np.float32)
baseline=volume('baseline',case,'lesion_v0');repaired=volume('repair19',case,'lesion_v0')
arrays=[z['target'][0],volume('baseline',case,'paired'),volume('repair19',case,'paired'),baseline,repaired,abs(repaired-baseline)]
titles=['Source reference','Baseline reconstruction','Repair19 reconstruction','Baseline generation','Repair19 generation','Absolute generated change']
fig,axs=plt.subplots(2,3,figsize=(7.204724,5.23622));fig.subplots_adjust(left=.04,right=.98,bottom=.06,top=.91,wspace=.12,hspace=.24)
for j,(ax,a,title) in enumerate(zip(axs.flat,arrays,titles)):
 ax.imshow(a[:,:,plane].T,origin='lower',cmap='magma' if j==5 else 'gray',vmin=0 if j==5 else -1,vmax=.15 if j==5 else 1,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([]);ax.set_title(title,pad=7);label(ax,string.ascii_lowercase[j])
fig.text(.5,.97,f'{case} | maximal lesion slice k={plane} | full 128 x 128 working grid',ha='center',fontsize=8)
fig.text(.5,.015,'Intensity: -1 to 1 (a-e); absolute change: 0 to 0.15 (f). Pixel = working voxel.',ha='center',fontsize=7)
save(fig,'Figure3_images')
(DATA/'representative_selection.json').write_text(json.dumps({'case':case,'rule':'Audit case nearest median per-case paired-boundary repair/B0 ratio; tie pseudonym','ratio':float(selection[case]),'slice_axis':2,'slice_index':plane,'slice_rule':'Maximal lesion area; first tie','crop':'full field','grayscale':[-1,1],'difference':[0,.15],'interpolation':'nearest','units':'working voxels'},indent=2))

# Full source-level contact sheets, all four existing variants, no image selection.
contact=OUT/'contact_sheets';contact.mkdir(exist_ok=True)
for axis in range(3):
 for page,start in enumerate(range(0,56,7),1):
  fig,axs=plt.subplots(7,8,figsize=(7.204724,7.244094));fig.subplots_adjust(left=.035,right=.995,bottom=.02,top=.84,wspace=.015,hspace=.15)
  for row,m in enumerate(mapping[start:start+7]):
   for k,name in enumerate(['lesion_v0','lesion_v1','null_v0','null_v1']):
    for j,model in enumerate(['baseline','repair19']):
     ax=axs[row,2*k+j];a=volume(model,m['case'],name);ax.imshow(np.take(a,64,axis=axis).T,origin='lower',cmap='gray',vmin=-1,vmax=1,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
     if row==0:ax.set_title(name.replace('_',' ')+'\n'+('B0' if j==0 else 'R19'),fontsize=5,pad=4)
     if k==0 and j==0:ax.set_ylabel(m['case'],fontsize=5,labelpad=2)
  fig.suptitle(f'All cases | axis {axis}, center slice 64 | page {page}/8 | grayscale [-1, 1]',fontsize=7,y=.985)
  stem=f'contacts_axis{axis}_{page:02d}';fig.canvas.draw();require_matplotlib_panel_alignment(fig,json_out=QA/f'{stem}.alignment.json',strict=True)
  fig.savefig(contact/f'{stem}.pdf');fig.savefig(contact/f'{stem}.png',dpi=600);plt.close(fig)
  print('CONTACT',axis,page,flush=True)
print('FIGURES COMPLETE',flush=True)


