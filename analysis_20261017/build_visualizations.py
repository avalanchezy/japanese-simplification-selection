"""Additional P04 visual analyses from the saved seed-42 release."""
from pathlib import Path
import json, zipfile, unicodedata, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pymupdf

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parents[2]
OUT=ROOT/'visualizations';OUT.mkdir(exist_ok=True)
DATA=OUT/'source-data';DATA.mkdir(exist_ok=True)
(ROOT/'source').mkdir(exist_ok=True)
archive=BASE/'deliveries/P04_LRE_Submission_20261016/Online_Resource_1.zip'
if archive.exists():
 z=zipfile.ZipFile(archive)
else:
 class ExtractedRelease:
  def read(self,name):return (ROOT.parent/name).read_bytes()
 z=ExtractedRelease()
def jl(name):return [json.loads(x) for x in z.read(name).splitlines() if x.strip()]
def norm(t):return ''.join(unicodedata.normalize('NFKC',t).split())
colors={'Full':'#6585B4','Random':'#A2ACBA','Matched':'#20A2AB','Joint':'#F06459'}
methods={'plain':'Full','random':'Random','lengthmatch':'Matched','joint':'Joint'}
plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.labelsize':9,'axes.titlesize':10,
 'xtick.labelsize':9,'ytick.labelsize':9,'axes.titleweight':'bold','axes.edgecolor':'#A7B1BE',
 'axes.linewidth':.65,'text.color':'#24344A','axes.labelcolor':'#24344A',
 'xtick.color':'#526174','ytick.color':'#526174','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
 'legend.frameon':False,'figure.facecolor':'white','savefig.facecolor':'white'})
def save(fig,stem):
 for ext in ['pdf','svg','png']:
  fig.savefig(OUT/(stem+'.'+ext),dpi=230,bbox_inches='tight',pad_inches=.08)
 shutil.copy2(OUT/(stem+'.pdf'),ROOT/'source'/(stem+'.pdf'))
 plt.close(fig)
def clean(ax):
 ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#E6EBF1',linewidth=.65);ax.set_axisbelow(True)
def ecdf(ax,values,color,label,lw=1.8):
 v=np.sort(values);ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',color=color,label=label,lw=lw)

selection=jl('runs/p04/selection/group-features.jsonl')
resource=pd.DataFrame(jl('runs/p04/lengthmatch-selection/group-features.jsonl'))
resource=resource.merge(pd.DataFrame(selection)[['id','cosine','bleu','joint']],on='id',validate='one_to_one')
manifest=json.loads(z.read('data/processed/p04/selection/selection-manifest.json'))
random_ids=set(manifest['subsets']['random-s42']['selected_ids'])
resource['random_selected']=resource.id.isin(random_ids)
resource[['id','source_length','mean_ratio','n_references','cosine','bleu','joint','joint_selected','lengthmatch_selected','random_selected']].to_csv(DATA/'training-selection.csv',index=False)
fig,axs=plt.subplots(2,2,figsize=(8.6,4.7),layout='constrained')
for ax,field,title,xlabel in zip(axs.flat,['source_length','mean_ratio','cosine','bleu'],
 ['(a) Source length','(b) Reference compression','(c) Semantic proximity','(d) Surface overlap'],
 ['Normalized source characters','Mean reference/source ratio','LaBSE cosine similarity','Sentence BLEU / 100']):
 for label,mask in [('Full',np.ones(len(resource),dtype=bool)),('Random',resource.random_selected),('Matched',resource.lengthmatch_selected),('Joint',resource.joint_selected)]:
  ecdf(ax,resource.loc[mask,field].to_numpy(),colors[label],label,2 if label=='Joint' else 1.5)
 ax.set(title=title,xlabel=xlabel,ylabel='Cumulative fraction',ylim=(0,1.03));clean(ax)
 if field=='source_length':ax.set_xlim(0,260)
 if field=='mean_ratio':ax.set_xlim(0,1.6)
 if field=='cosine':ax.set_xlim(.3,1)
 if field=='bleu':ax.set_xlim(0,1)
axs[0,0].legend(ncol=2,loc='lower right',fontsize=9)
save(fig,'selection-distributions')

records=[];category_names=['Copy','Shorter\nrewrite','Other\nrewrite']
for domain in ['jados','matcha']:
 for method,label in methods.items():
  for row in jl(f'runs/p04/final/{domain}/{method}.jsonl'):
   s,p=norm(row['source']),norm(row['prediction']);ratio=len(p)/max(1,len(s))
   category=0 if p==s else 1 if len(p)<len(s) else 2
   records.append(dict(domain=domain,method=method,label=label,id=row['id'],length_ratio=ratio,category=category))
outputs=pd.DataFrame(records);outputs.to_csv(DATA/'output-behavior.csv',index=False)
fig,axs=plt.subplots(2,2,figsize=(8.6,5.2),layout='constrained',gridspec_kw={'height_ratios':[.95,1.15]})
transition_data=[]
cmap=LinearSegmentedColormap.from_list('coral',['#FFF9F5','#FBD1BC','#ED775F'])
for col,domain in enumerate(['jados','matcha']):
 ax=axs[0,col]
 for method,label in methods.items():
  vals=outputs[(outputs.domain==domain)&(outputs.method==method)].length_ratio.to_numpy()
  ecdf(ax,vals,colors[label],label,2 if label=='Joint' else 1.5)
 ax.axvline(1,color='#8795A8',lw=.8,ls=(0,(3,3)),zorder=0)
 ax.set(title=f'({"ab"[col]}) {domain.upper()} output length',xlabel='Normalized output/source ratio',ylabel='Cumulative fraction',xlim=(0,1.8),ylim=(0,1.03));clean(ax)
 if col==0:ax.legend(ncol=2,loc='lower right',fontsize=9)
 a=outputs[(outputs.domain==domain)&(outputs.method=='lengthmatch')].set_index('id')
 b=outputs[(outputs.domain==domain)&(outputs.method=='joint')].set_index('id')
 assert set(a.index)==set(b.index)
 matrix=np.zeros((3,3),dtype=int)
 for ident in a.index:matrix[int(a.loc[ident,'category']),int(b.loc[ident,'category'])]+=1
 ax=axs[1,col];percent=matrix/matrix.sum()*100
 ax.pcolormesh(np.arange(4)-.5,np.arange(4)-.5,percent,cmap=cmap,vmin=0,vmax=65,shading='flat')
 ax.set_ylim(2.5,-.5)
 for i in range(3):
  for j in range(3):
   ax.text(j,i,f'{percent[i,j]:.1f}%\n(n={matrix[i,j]:,})',ha='center',va='center',fontsize=9.3,color='#5F2F28' if percent[i,j]<45 else 'white')
   transition_data.append(dict(domain=domain,matched_category=category_names[i].replace('\n',' '),joint_category=category_names[j].replace('\n',' '),n=int(matrix[i,j]),percent=float(percent[i,j])))
 ax.set(title=f'({"cd"[col]}) {domain.upper()} paired transitions',xticks=range(3),yticks=range(3),xticklabels=category_names,yticklabels=category_names,xlabel='Joint',ylabel='Matched')
 ax.tick_params(length=0);ax.spines[:].set_visible(False)
pd.DataFrame(transition_data).to_csv(DATA/'paired-transitions.csv',index=False)
save(fig,'output-distributions')

ratings=jl('runs/p04/final-human/expert-confirmed-20260926/normalized-records.jsonl')+jl('runs/p04/final-human/additional-v2-20260926/normalized-additional-records.jsonl')
counts=[];fig,axs=plt.subplots(2,2,figsize=(8.6,4.35),layout='constrained')
for r,axis in enumerate(['D','B']):
 for c,domain in enumerate(['jados','matcha']):
  ax=axs[r,c];palette=['#E6EBF2','#8FCACD','#138F99'] if axis=='B' else ['#E6EBF2','#F8B6A2','#EB7058']
  left=np.zeros(3)
  for score in [0,1,2]:
   ns=[sum(x['domain']==domain and x['method']==m and x['scores'][axis]==score for x in ratings) for m in ['plain','lengthmatch','joint']]
   totals=[sum(x['domain']==domain and x['method']==m for x in ratings) for m in ['plain','lengthmatch','joint']]
   assert totals==[120,120,120]
   pct=np.array(ns)/np.array(totals)*100
   ax.barh([2,1,0],pct,left=left,height=.58,color=palette[score],label=str(score),edgecolor='white',linewidth=.8)
   for i,(n,p) in enumerate(zip(ns,pct)):
    if p>=8:ax.text(left[i]+p/2,2-i,f'{p:.1f}%',va='center',ha='center',fontsize=9,color='#25425A' if score<2 else 'white')
    counts.append(dict(domain=domain,axis=axis,method=['plain','lengthmatch','joint'][i],score=score,n=n,denominator=120,percent=p))
   left+=pct
  ax.set(yticks=[2,1,0],yticklabels=['Full','Matched','Joint'],xlim=(0,100),xticks=[0,25,50,75,100],xlabel='Share of expert ratings (%)')
  ax.set_title(f'({"abcd"[r*2+c]}) {domain.upper()} · '+('Simplification D' if axis=='D' else 'Content B'),loc='left',pad=12)
  ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
  ax.legend(ncol=3,loc='lower right',bbox_to_anchor=(1.01,1.015),fontsize=9,handlelength=1.1,columnspacing=.7,borderaxespad=0)
pd.DataFrame(counts).to_csv(DATA/'expert-rating-distributions.csv',index=False)
save(fig,'expert-distributions')

summary={'source_groups':len(resource),'joint_groups':int(resource.joint_selected.sum()),'matched_groups':int(resource.lengthmatch_selected.sum()),'random_groups':int(resource.random_selected.sum()),'output_rows':len(outputs),'expert_ratings':len(ratings),'transitions':transition_data}
(ROOT/'visualization-summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
for pdf in OUT.glob('*.pdf'):
 with pymupdf.open(pdf) as d:d[0].get_pixmap(matrix=pymupdf.Matrix(1.7,1.7),alpha=False).save(OUT/(pdf.stem+'-render.png'))
print(json.dumps({k:v for k,v in summary.items() if k!='transitions'},indent=2))
