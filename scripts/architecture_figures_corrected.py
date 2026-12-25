"""Draw the two architecture diagrams (Fig. 1 of the paper and Fig. S1 of the supplementary).

Usage, from the repository root: python scripts/architecture_figures_corrected.py [out_dir]
Fig. S1 is the draft diagram of generate_architecture_figures.py with corrected labels; its AUC values are read
from results/. Fig. 1 (CORAL against CC-CORAL) is drawn here and follows Algorithm 1.
"""
import pathlib, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.transforms import Bbox

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = ROOT / 'results'
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'paper/figures_v29'
DRAFT = ROOT / 'scripts/generate_architecture_figures.py'
META = {'CreationDate': None}

# ---------------------------------------------------------------- Fig. S1, pipeline
src=DRAFT.read_text(encoding='utf-8')
def r(a,b,n=1):
    global src
    assert src.count(a)>=n,(a,src.count(a)); src=src.replace(a,b)
r('"Calibration (Brier 3.11x degradation)\\n"','"Calibration (Brier vs. prevalence-only baseline)\\n"')
r('"Threshold sweep (t*=0.31 vs default 0.50)\\n"','"Threshold sweep (tuned on 30%, tested on 70%)\\n"')
r('"Statistical tests (McNemar, Bootstrap CI)"','"Statistical tests (subject-clustered bootstrap)"')
r('round,pad=0.02,rounding_size=0.04','round,pad=0.0,rounding_size=0.02')   # boxes no longer overlap
r('fontsize=6.5','fontsize=5.1')   # every line fits inside its box
r('''    ax.text(
        cx + col_w + 0.03 + col_w * 0.72,
        y3 + h3 * 0.22,
        "(proposed)",''','''    ax.text(
        -5, -5,
        "",''')   # stray label printed over DANN
r('"fig9_system_architecture")\n    print','"fig9_system_architecture_corrected")\n    print')
r('N=5,875 | 42 patients\\n(severity labels)','N=5,875\\n42 patients\\n(severity labels)')
# label directly under the GroupKFold box and no wider than it; the arrow to the diagnostics starts below it
r('        y4 - 0.018,\n','        y4 - 0.007,\n')
r('_arrow(ax, (cx + usable_w / 2, y4), (cx + usable_w / 2, y4 - 0.04), lw=1.6)','_arrow(ax, (cx + usable_w / 2, y4 - 0.052), (cx + usable_w / 2, y4 - 0.092), lw=1.6)')
r('y5, h5 = 0.16, 0.10','y5, h5 = 0.14, 0.10')
r('CC-CORAL (proposed)\\nDANN', 'CC-CORAL\\nDANN')
t4 = pd.read_csv(R / 'tables/primary_table4_groupkfold.csv').set_index('Learner'); m = pd.read_csv(R / 'robust_grid_summary.csv'); m = m[(m.corpus == 'Sakar') & (m.method != 'stack') & (m.covariance != 'uncentred')][['at_defaults', 'median', 'at_grouped_tuning']].stack()
r('"Random split\\nAUC: 0.972"', f'"Random split\\nXGBoost\\nAUC {t4.loc["XGBoost", "Random-split AUC"]:.3f}"')
r('"GroupKFold\\nAUC: 0.478\\n(patient-disjoint)"', f'"GroupKFold\\nXGBoost\\nAUC {t4.loc["XGBoost", "GroupKFold AUC"]:.3f}"')
r('"Cross-corpus\\nAUC: 0.55–0.72"', f'"Cross-corpus\\nSakar AUC\\n{m.min():.2f}–{m.max():.2f}"')
r('Near chance — identity leakage', 'No better\\nthan chance')

def save_cropped(fig, stem):
    """Crop to the drawn boxes and labels, without the empty strip under the last box."""
    fig.canvas.draw(); ax=fig.axes[0]
    ext=[p.get_window_extent() for p in ax.patches]+[t.get_window_extent() for t in ax.texts if t.get_text().strip()]
    fig.savefig(OUT / f'{stem}.pdf', bbox_inches=Bbox.union(ext).transformed(fig.dpi_scale_trans.inverted()).padded(.03), metadata=META)
    plt.close(fig)

g={'__file__':str(DRAFT),'__name__':'x'}
exec(compile(src,'fig9','exec'),g)
g['save_fig']=save_cropped; g['setup_style'](); g['fig9_system_architecture']()

# ---------------------------------------------------------------- Fig. 1, CORAL and CC-CORAL
plt.rcdefaults()
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'pdf.fonttype':42,'mathtext.fontset':'dejavusans'})
INK,LIGHT,MID='#202020','#EDEDED','#C9C9C9'
W,H=3.5,2.80
fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis('off')
CW,BH=1.68,.27; XL,XR=.02,W-.02-CW; FS=7.3
ROWS=[2.33,1.94,1.55,1.16,.77]          # box bottoms, shared by both columns
TEXTS=[]
def box(x,y,w,t,fc,fs=FS):
    p=FancyBboxPatch((x,y),w,BH,boxstyle='round,pad=0,rounding_size=0.05',fc=fc,ec=INK,lw=.8); ax.add_patch(p)
    TEXTS.append((ax.text(x+w/2,y+BH/2,t,ha='center',va='center',fontsize=fs,color='black'),(x,y,w,BH)))
def arrow(x0,y0,x1,y1): ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='-|>',mutation_scale=6,lw=.8,color=INK,shrinkA=0,shrinkB=0))
def down(x,i,x1=None): arrow(x,ROWS[i],x if x1 is None else x1,ROWS[i+1]+BH)
for x,t in ((XL,'Standard CORAL'),(XR,'CC-CORAL')):
    ax.text(x+CW/2,2.70,t,ha='center',va='center',fontsize=8,fontweight='bold')
ax.plot([W/2,W/2],[.38,2.78],ls=(0,(4,3)),lw=.7,color='#909090')
# --- CORAL
c=XL+CW/2
for y,t in zip(ROWS,[r'Source $X_S$,  target $X_T$',r'$C_S=\mathrm{cov}(X_S)+\lambda I$',r'$W=C_S^{-1/2}\,C_T^{1/2}$',
                     r'$x_i^{\mathrm{adapt}}=x_i\,W$',r'Train SVM on $X_S^{\mathrm{adapt}}$']): box(XL,y,CW,t,LIGHT)
for i in range(4): down(c,i)
# --- CC-CORAL: one branch per class
c=XR+CW/2; g=.08; h=(CW-g)/2; a,b=XR+h/2,XR+CW-h/2
box(XR,ROWS[0],CW,r'Source $(X_S,y_S)$,  target $X_T$',MID)
for x,k in ((XR,0),(XR+h+g,1)):
    box(x,ROWS[1],h,r'$C_S^{(%d)}$, class %d'%(k,k),MID)
    box(x,ROWS[2],h,r'$W^{(%d)}$'%k,MID)
box(XR,ROWS[3],CW,r'$x_i^{\mathrm{adapt}}=x_i\,W^{(y_i)}$',MID)
box(XR,ROWS[4],CW,r'Train SVM on $X_S^{\mathrm{adapt}}$',MID)
for x in (a,b): down(x,0); down(x,1); down(x,2)
down(c,3)
# --- what each does
for x,l1,l2 in ((XL,'One transform for all samples;','class structure is ignored'),(XR,'One transform per class;','class structure is kept')):
    for y,l in ((.63,l1),(.49,l2)): ax.text(x+CW/2,y,l,ha='center',va='center',fontsize=6.8)
for y,l in ((.24,r'Both: $C_T=\mathrm{cov}(X_T)+\lambda I$; target samples are'),(.09,'scored directly, without a transform')):
    ax.text(W/2,y,l,ha='center',va='center',fontsize=6.8,bbox=dict(fc='white',ec='none',pad=1.2))
# --- fail if any label leaves its box
fig.canvas.draw(); inv=ax.transData.inverted(); bad=0
for t,(x,y,w,hh) in TEXTS:
    e=t.get_window_extent().transformed(inv)
    if e.x0<x+.02 or e.x1>x+w-.02 or e.y0<y or e.y1>y+hh: bad+=1; print('OVERFLOW',t.get_text(),round(e.x0-x,3),round(x+w-e.x1,3))
assert bad==0, 'a label leaves its box'
fig.savefig(OUT / 'fig10_cc_coral_architecture_corrected.pdf', metadata=META)
print('saved both diagrams to', OUT)
