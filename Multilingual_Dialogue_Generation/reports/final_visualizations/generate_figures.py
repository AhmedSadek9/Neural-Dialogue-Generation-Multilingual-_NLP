"""Regenerate report figures from saved aggregate source CSVs. No training or dataset writes."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import subprocess, shutil
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'source_data'; FIG=ROOT/'figures'; DIAG=ROOT/'diagrams'
FIG.mkdir(exist_ok=True); DIAG.mkdir(exist_ok=True)
BLUE='#246A9B'; TEAL='#16877F'; GOLD='#D39A37'; GRAY='#80919F'; INK='#182D40'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':INK,'text.color':INK,'axes.edgecolor':'#B4C0C9','xtick.color':INK,'ytick.color':INK,'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'none','axes.titleweight':'bold'})
def read(n):return pd.read_csv(DATA/(n+'.csv'))
def chart(title,subtitle,ylabel='',size=(9,5.4)):
 f,ax=plt.subplots(figsize=size); f.subplots_adjust(left=.13,right=.96,bottom=.19,top=.79)
 f.text(.06,.93,title,fontsize=18,fontweight='bold');f.text(.06,.855,subtitle,fontsize=10,color='#506679',wrap=True)
 ax.set_ylabel(ylabel); ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True);return f,ax
def save(f,name,note):
 f.text(.06,.035,note,fontsize=8.4,color='#506679',wrap=True)
 for ext in ['png','svg']:f.savefig(FIG/(name+'.'+ext),dpi=220,bbox_inches='tight',pad_inches=.2)
 plt.close(f)
def labels(ax,bars,fmt='{:.2f}',pad=4):ax.bar_label(bars,labels=[fmt.format(b.get_height()) for b in bars],padding=pad,fontsize=9)
def legend(ax):ax.legend(frameon=False,loc='best')
# Dataset figures
s=read('final_sample_summary').set_index('split').loc[['train','validation','test']];x=np.arange(3)
f,a=chart('Frozen Anees v1.0 dataset','691,885 retained context–response samples | bilingual distribution','Samples')
b=a.bar(x-.19,s.en,.38,label='English',color=BLUE);c=a.bar(x+.19,s.ar,.38,label='Arabic',color=TEAL);labels(a,b,'{:,.0f}');labels(a,c,'{:,.0f}');a.set_xticks(x,['Train','Validation','Test']);a.set_ylim(0,325000);a.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'));legend(a);save(f,'01_split_language_distribution','Source: final_sample_summary.csv; counts also checked against the frozen JSONL files.')
s=read('conversation_pipeline');f,a=chart('Conversation retention through the pipeline','Conversation-level counts, not context–response sample counts','Conversation records',size=(10,5.7));b=a.bar(range(5),s.conversations,color=[GRAY,BLUE,BLUE,TEAL,TEAL]);labels(a,b,'{:,.0f}');a.set_xticks(range(5),['Raw','Exact\ncleaning','Quality\nfiltering','Semantic\nquarantine','Active in\nfinal JSONL']);a.set_ylim(0,145000);a.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'));save(f,'02_conversation_retention','Source: cumulative technical README and recorded audit counts. Last stage reflects sample deduplication; not another conversation filter.')
s=read('history_length_counts').groupby(['split','history_turns']).samples.sum().unstack(fill_value=0).loc[['train','validation','test']];p=s.div(s.sum(axis=1),axis=0)*100;f,a=chart('Available dialogue history','History excludes the current input; the model retains at most two prior turns','Share of samples (%)');bottom=np.zeros(3)
for n,color in zip(p.columns,[GRAY,BLUE,TEAL]):
 b=a.bar(range(3),p[n],bottom=bottom,label=f'{n} prior turn(s)',color=color);a.bar_label(b,labels=[f'{v:.1f}%' if v>5 else '' for v in p[n]],label_type='center',color='white',fontsize=10);bottom+=p[n].values
a.set_xticks(range(3),['Train','Validation','Test']);a.set_ylim(0,115);a.legend(frameon=False,ncol=3,loc='upper center');save(f,'03_history_length_distribution','Source: direct streaming count of train.jsonl, validation.jsonl and test.jsonl; no text exported.')
s=read('quality_summary').set_index('language').loc[['en','ar']];f,a=chart('Automated quality flags in cleaned training conversations','Flag categories overlap; a flag indicates a review candidate, not a proven defect','Flagged conversations');x=np.arange(4);cols=['wrong_script','repeated_turns','corrupted_characters','word_repetition'];b=a.bar(x-.18,s.loc['en',cols],.36,label='English',color=BLUE);c=a.bar(x+.18,s.loc['ar',cols],.36,label='Arabic',color=TEAL);labels(a,b,'{:.0f}');labels(a,c,'{:.0f}');a.set_xticks(x,['Wrong script','Repeated turns','Corrupted\ncharacters','Word repetition']);a.set_ylim(0,500);legend(a);save(f,'04_quality_flags','Source: quality_summary.csv; audited 51,594 English and 51,554 Arabic training conversations.')
s=read('semantic_calibration');f,a=chart('Ordered matching improves candidate classification','Additional 120-pair query-set evaluation | AI-assisted labels, not independent human gold','Score (%)');x=np.arange(3);cols=['precision','recall','f1'];b=a.bar(x-.18,s.loc[0,cols].astype(float)*100,.36,label='Prefix cosine (0.74)',color=GRAY);c=a.bar(x+.18,s.loc[1,cols].astype(float)*100,.36,label='Ordered DP (0.50)',color=TEAL);labels(a,b,'{:.1f}');labels(a,c,'{:.1f}');a.set_xticks(x,['Precision','Recall','F1']);a.set_ylim(0,120);legend(a);save(f,'05_semantic_screening','Source: notebook 02, original cell 50. Candidate-restricted results do not establish corpus-wide recall.')
s=read('suffix_final_counts');f,a=chart('Follow-up review of 417 suffix candidates','Final AI-assisted labels after sample-level and source review | human verification pending','Candidates');b=a.bar(range(5),s['count'],color=[BLUE,GRAY,GOLD,GOLD,GOLD]);labels(a,b,'{:.0f}');a.set_xticks(range(5),['Similar\ntopic','Unrelated','Partial Q&A\noverlap','Template\nvariant','Partial response\noverlap']);a.set_ylim(0,325);save(f,'06_suffix_adjudication','Source: 417-row review, 13-case adjudication and two source resolutions. Zero confirmed full-conversation duplicates in reviewed candidates.')
# Training
for name,title in [('pilot','Pilot (20K)'),('scale','Scale (100K)'),('full','Full (548,748)')]:
 s=read(name+'_history');f,a=chart(title+' training curves','Common 2,000-example development set | token-weighted cross-entropy','Loss');a.plot(s.epoch,s.train_loss,'o-',label='Training',color=BLUE,lw=2);a.plot(s.epoch,s.validation_loss,'s-',label='Development',color=TEAL,lw=2);a.set_xticks(s.epoch.astype(int));a.set_xlabel('Epoch');legend(a);a.annotate(f'{s.validation_loss.iloc[-1]:.4f}',(s.epoch.iloc[-1],s.validation_loss.iloc[-1]),xytext=(-6,16),textcoords='offset points',ha='right',color=TEAL);save(f,'07_'+name+'_loss_curves','Source: saved notebook 03 training results. '+('Fixed three epochs.' if name=='pilot' else 'Patience = 2; six epochs completed, early stopping did not trigger.'))
s=read('scale_comparison');f,a=chart('Development perplexity improves with training scale','Same 2,000-example development set; pilot has 3 epochs, scale/full have 6','Perplexity');b=a.bar(range(3),s.best_perplexity,color=[GRAY,BLUE,TEAL]);labels(a,b);a.set_xticks(range(3),['Pilot 20K','Scale 100K','Full 548K']);a.set_ylim(0,145);save(f,'08_scale_comparison','Source: notebook 03, original cell 35. Scale and epoch budget both vary; not an isolated causal data-size experiment.')
s=read('learning_rate');f,a=chart('Controlled learning-rate continuation','Two 100K-sample, one-epoch continuations from the full checkpoint | common development set','Development loss');a.scatter(range(3),s.validation_loss,s=100,c=[GRAY,BLUE,TEAL],zorder=3);a.set_xticks(range(3),['Full baseline','LR 0.001','LR 0.0003']);a.set_ylim(3.54,3.62)
for i,v in enumerate(s.validation_loss):a.annotate(f'{v:.4f}',(i,v),xytext=(0,10),textcoords='offset points',ha='center')
save(f,'09_learning_rate','Source: notebook 03, original cell 44. Axis zoomed for small differences; 0.0003 selected for lower validation loss.')
s=read('context_ablation');f,a=chart('Context ablation','1,714 matched development examples; same model with and without history','Token loss');a.scatter([0,1],s.validation_loss,s=100,c=[TEAL,GRAY],zorder=3);a.set_xticks([0,1],['With context','Without context']);a.set_xlim(-.4,1.4);a.set_ylim(3.55,3.75)
for i,v in enumerate(s.validation_loss):a.annotate(f'{v:.4f}',(i,v),xytext=(0,10),textcoords='offset points',ha='center')
save(f,'10_context_ablation','Source: notebook 03, original cell 41. Loss reduction = 0.0884. Axis zoomed; no test-set tuning.')
s=read('full_validation');t=read('test_loss').iloc[0];f,a=chart('Frozen model: complete validation and test','Full validation n=67,710; held-out test n=75,427 | same tokenizer and token-loss definition','Perplexity');x=np.arange(3);v=[s.iloc[1].perplexity,s.iloc[1].english_perplexity,s.iloc[1].arabic_perplexity];w=[t.test_perplexity,t.english_perplexity,t.arabic_perplexity];b=a.bar(x-.18,v,.36,label='Validation',color=BLUE);c=a.bar(x+.18,w,.36,label='Test',color=TEAL);labels(a,b);labels(a,c);a.set_xticks(x,['Overall','English','Arabic']);a.set_ylim(0,50);legend(a);save(f,'11_full_validation_test','Source: notebook 03, original cells 46 and 58. These are not the 2,000-example development losses.')
# generation
s=read('validation_generation');s=s[s.model=='tuned_lr_0.0003'];strategies=['greedy','constrained_greedy','constrained_beam'];x=np.arange(3)
for metric,title,ylabel,fmt,file in [('repetition_percent','Decoding: repeated word trigrams','Responses with repetition (%)','{:.0f}','12_decoding_repetition'),('average_latency_ms','Decoding: generation latency','Mean milliseconds per response','{:.1f}','13_decoding_latency')]:
 f,a=chart(title,'Tuned checkpoint | 100 validation prompts per language per strategy',ylabel);en=s[s.language=='en'].set_index('strategy').loc[strategies];ar=s[s.language=='ar'].set_index('strategy').loc[strategies];b=a.bar(x-.18,en[metric],.36,label='English',color=BLUE);c=a.bar(x+.18,ar[metric],.36,label='Arabic',color=TEAL);labels(a,b,fmt);labels(a,c,fmt);a.set_xticks(x,['Greedy','Constrained\ngreedy','Constrained\nbeam']);a.set_ylim(0,max(s[metric])*1.27);legend(a);save(f,file,'Source: notebook 03, original cell 54. Latency is environment-specific; word repetition differs from token no-repeat constraint.')
s=read('human_review');s=s[s.strategy=='constrained_beam'].groupby('model')[['mean_relevance','mean_fluency','mean_coherence']].mean();f,a=chart('Blind human review: constrained beam','24 prompts (12 per language) per checkpoint | one reviewer, ordinal 0–2 scores','Mean score (0–2)');x=np.arange(3);b=a.bar(x-.18,s.loc['full_baseline'],.36,label='Full baseline',color=GRAY);c=a.bar(x+.18,s.loc['tuned_lr_0.0003'],.36,label='Tuned',color=TEAL);labels(a,b);labels(a,c);a.set_xticks(x,['Relevance','Fluency','Coherence']);a.set_ylim(0,2.4);legend(a);save(f,'14_human_review','Source: notebook 03, original cell 55. Descriptive means only; the sample is small and no significance test is claimed.')
s=read('test_generation').set_index('language');f,a=chart('Held-out generation: lexical similarity','1,000 fixed benchmark prompts | 500 per language | frozen constrained beam','Metric score (0–100)');x=np.arange(3);cols=['BLEU','ROUGE_L','chrF'];b=a.bar(x-.18,s.loc['en',cols],.36,label='English',color=BLUE);c=a.bar(x+.18,s.loc['ar',cols],.36,label='Arabic',color=TEAL);labels(a,b);labels(a,c);a.set_xticks(x,['BLEU','ROUGE-L','chrF']);a.set_ylim(0,20);legend(a);save(f,'15_test_generation_lexical','Source: notebook 03, original cell 61. Low lexical scores reflect limitations; one reference does not exhaust valid dialogue replies.')
s=read('SENSITIVITY_METRICS_20261208_173028_232023');s=s[s.language=='all'];f,a=chart('Post-hoc leakage sensitivity','Exclude 12 validation and 6 test samples from metric aggregation only','Change in token loss × 10⁵');vals=[]
for split in ['validation','test']:
 z=s[s.split==split].set_index('scope');vals.append((z.loc['sensitivity','loss']-z.loc['original','loss'])*1e5)
b=a.bar([0,1],vals,color=[BLUE,TEAL],width=.46);a.set_xticks([0,1],['Validation','Test']);a.set_ylim(-6,1);a.axhline(0,color=GRAY,lw=1);labels(a,b,'{:.4f}',3);save(f,'16_sensitivity_loss_delta','Source: recorded CUDA sensitivity CSV. Small changes support retention for this model, not proof of no leakage.')
if shutil.which('dot'):
 for p in DIAG.glob('*.dot'):
  for ext in ['svg','png']:
   subprocess.run(['dot','-T'+ext, '-Gdpi=180',str(p),'-o',str(p.with_suffix('.'+ext))],check=True)
else:print('Graphviz dot not installed; chart regeneration complete, existing diagram renders retained.')
print('Report-ready figures generated:',len(list(FIG.glob('*.png'))))
