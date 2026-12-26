# -*- coding: utf-8 -*-
"""Generate all main and supplementary figures for the topoMSCL manuscript."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'data' / 'figure_inputs'
FIG = ROOT / 'figures'
FIG.mkdir(parents=True, exist_ok=True)

BLUE = '#2f5597'
LIGHT_BLUE = '#8fb3e2'
ORANGE = '#e97132'
GREEN = '#4e8542'
RED = '#c00000'
GREY = '#6f7b8a'
LIGHT_GREY = '#d9dde3'
DARK = '#20242a'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9.5,
    'axes.titlesize': 11,
    'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.2,
    'figure.dpi': 300,
    'savefig.dpi': 600,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

def save(fig, name):
    fig.savefig(FIG / f'{name}.png', bbox_inches='tight')
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)

def panel_label(ax, label):
    ax.text(-0.16, 1.07, label, transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom', ha='left')

def clean_ticks(ax):
    ax.tick_params(direction='out', length=3, width=0.8)
    ax.grid(axis='y', color='#e7eaef', linewidth=0.7, zorder=0)

route = pd.read_csv(OUT / 'route_main_table.csv').set_index('dataset')
loocv = pd.read_csv(OUT / 'p0_loocv_cons_disc_per_dataset.csv')
loocv_map = loocv.set_index(loocv.columns[0]).iloc[:, -1].rename('loocv_cons_disc')
route = route.join(loocv_map, how='left')

# ---------------------------------------------------------------- Fig. 1
fig, ax = plt.subplots(figsize=(7.0, 5.2))
ax.set_xlim(0, 10.25); ax.set_ylim(-0.5, 10); ax.axis('off')

_PAD = 0.06
def box(x, y, w, h, text, fc, ec='#30343b', fs=9.0, lw=1.0):
    """Rounded box; returns the outer-edge geometry (including the boxstyle pad) so that
    every connector can dock exactly on the drawn border."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad={_PAD},rounding_size=0.10',
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))
    ax.text(x+w/2, y+h/2, text, ha='center', va='center', fontsize=fs, color=DARK,
            linespacing=1.3, zorder=3)
    return dict(l=x-_PAD, r=x+w+_PAD, b=y-_PAD, t=y+h+_PAD, cx=x+w/2, cy=y+h/2)

def arrow(x1, y1, x2, y2, color='#30343b', lw=1.0):
    """Arrow with zero shrink: tail starts exactly at (x1, y1), tip ends exactly at (x2, y2)."""
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=9,
                                 linewidth=lw, color=color, shrinkA=0, shrinkB=0, zorder=1))

def poly(pts, color=GREY, lw=1.0):
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=lw, zorder=1,
            solid_capstyle='butt', solid_joinstyle='miter')

# ---- boxes -------------------------------------------------------------
ax.text(0.15, 9.62, 'a', fontsize=11, fontweight='bold', color=DARK)
ax.text(0.52, 9.62, 'Direction-field-guided weakly supervised training', fontsize=10.0, fontweight='bold', color=BLUE)
a1 = box(0.25, 7.85, 2.30, 1.05, 'centered expression\nPCA32 input', '#eef3fb', fs=8.6)
a2 = box(3.00, 7.85, 2.30, 1.05, 'MLP encoder\n32→256→64→32', '#d9e2f3', fs=8.6)
a3 = box(5.75, 7.85, 2.30, 1.05, '34-D embedding\nz + [cosθ, sinθ]', '#c9daf4', fs=8.6)
a4 = box(8.45, 7.85, 1.45, 1.05, 'readout\nclustering', '#eef3fb', fs=8.6)
loss = box(2.95, 5.95, 5.25, 1.35, 'two-view contrast + topology\n+ direction alignment + ranking\n+ phase + optional NeighborHead', '#fff1de', fs=7.6)
dfld = box(0.25, 5.25, 2.30, 0.78, 'direction field\n(milestone/DPT)', '#f9dcc5', fs=8.6)
mlab = box(0.25, 4.15, 2.30, 0.78, 'milestone labels\n+ annotated k', '#f2f2f2', fs=8.6)

ax.text(0.15, 3.56, 'b', fontsize=11, fontweight='bold', color=DARK)
ax.text(0.52, 3.56, 'Configuration routing', fontsize=10.0, fontweight='bold', color=BLUE)
rt = box(2.90, 2.68, 4.10, 0.70, 'N, pc2_sil; k from annotation\n(no milestone labels or direction)', '#eef3fb', fs=7.5)
r1 = box(0.25, 1.46, 2.20, 0.78, 'N < 80\npa4r8s10', '#e2efda', fs=8.5)
r2 = box(2.70, 1.46, 2.20, 0.78, 'pc2_sil > 0.51\ng27s10', '#d9e2f3', fs=8.5)
r3 = box(5.15, 1.46, 2.20, 0.78, 'low score, N > 1500\nnh0all', '#fff1de', fs=8.5)
r4 = box(7.60, 1.46, 2.20, 0.78, 'otherwise\npa1e4all', '#f2f2f2', fs=8.5)

ax.text(0.15, 1.02, 'c', fontsize=11, fontweight='bold', color=DARK)
ax.text(0.52, 1.02, 'Ten-seed readout', fontsize=10.0, fontweight='bold', color=BLUE)
c1 = box(0.25, -0.15, 2.25, 0.72, '10 seed embeddings', '#eef3fb', fs=8.2)
c2 = box(3.00, -0.15, 2.35, 0.72, 'co-association\nspectral consensus', '#d9e2f3', fs=8.2)
c3 = box(5.75, -0.15, 2.35, 0.72, 'optional GPA mean\n+ KMeans (alternative)', '#e2efda', fs=7.1)
c4 = box(8.45, -0.15, 1.35, 0.72, 'ARI vs.\ngold', '#f2f2f2', fs=8.6)

# ---- panel a connectors -----------------------------------------------
for s, t in ((a1, a2), (a2, a3), (a3, a4)):
    arrow(s['r'], s['cy'], t['l'], t['cy'])
# encoder <-> training objective (down into the loss box, up from the loss box to the embedding)
arrow(a2['cx'], a2['b'], a2['cx'], loss['t'], color=ORANGE)
arrow(6.90, loss['t'], 6.90, a3['b'], color=ORANGE)
# direction field feeds the loss box (diagonal, tip exactly on the loss-box border)
arrow(dfld['r'], dfld['cy'], 3.25, loss['b'], color=ORANGE)
ax.text(dfld['r'] + 0.11, dfld['cy'] - 0.06, 'training only', ha='left', va='top', fontsize=7.8, color=ORANGE)
# label-derived information routed outside the panels: labels -> ARI box
poly([(mlab['r'], mlab['cy']), (10.12, mlab['cy']), (10.12, c4['cy'])])
arrow(10.12, c4['cy'], c4['r'], c4['cy'])
ax.text(6.15, mlab['cy'] + 0.08, 'labels: evaluation + gold/gold-style fields; k: routing + readout',
        ha='center', va='bottom', fontsize=7.2, color=GREY)

# ---- panel b connectors -----------------------------------------------
for t in (r1, r2, r3, r4):
    arrow(rt['cx'], rt['b'], t['cx'], t['t'])

# ---- panel c connectors -----------------------------------------------
arrow(c1['r'], c1['cy'], c2['l'], c2['cy'])            # consensus branch: readout -> consensus
arrow(c3['r'], c3['cy'], c4['l'], c4['cy'])            # GPA alternative -> evaluation
# alternative readout branch: up from the seed-embedding box, then down into the GPA box
y_alt = 0.84
poly([(c1['cx'], c1['t']), (c1['cx'], y_alt), (c3['cx'], y_alt)])
arrow(c3['cx'], y_alt, c3['cx'], c3['t'])
# consensus branch: down from the consensus box, then up into the evaluation box
y_bot = -0.40
poly([(c2['cx'], c2['b']), (c2['cx'], y_bot), (c4['cx'], y_bot)])
arrow(c4['cx'], y_bot, c4['cx'], c4['b'])
save(fig, 'topomscl_fig1_overview')
import sys as _sys
if '--fig1only' in _sys.argv:
    raise SystemExit(0)

# ---------------------------------------------------------------- Fig. 2
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.65), gridspec_kw={'width_ratios':[1.45,1.0,1.35]})
ax = axs[0]
names = ['PCA32 km','PCA32 cons','g27s10','nh0all','pa1e4all','routed','LOOCV']
vals = [0.3259,0.3296,0.4233,0.4907,0.4990,0.5279,0.5150]
colors = [LIGHT_GREY,'#aab1bb','#b8cce7','#f6c99c','#f0aa61',BLUE,'#5b7fb4']
ax.bar(range(len(vals)), vals, color=colors, width=0.72)
ax.set_xticks(range(len(vals))); ax.set_xticklabels(names, rotation=90, ha='center', fontsize=7.6)
ax.set_ylabel('ARI'); ax.set_ylim(0,0.62); clean_ticks(ax)
ax.axhline(0.3259, color=GREY, ls='--', lw=0.8)
panel_label(ax,'a')
ax = axs[1]
ax.scatter(route['routed_cons_km_disc'], route['loocv_cons_disc'], s=16, color=BLUE, alpha=.82, edgecolor='none')
lims=[0.04,1.0]; ax.plot(lims,lims,color=GREY,ls='--',lw=.8)
ax.set_xlabel('in-sample routed cons_disc'); ax.set_ylabel('LOOCV cons_disc')
ax.set_xlim(lims); ax.set_ylim(lims); clean_ticks(ax); panel_label(ax,'b')
ax.text(.07,.88,'vs PCA32 km\n23/27 wins\n$p=1.10×10^{-5}$', transform=ax.transAxes, fontsize=7.8)
ax = axs[2]
s = route['delta_pca_cons_disc'].sort_values()
y = np.arange(len(s)); cols = [RED if v<0 else BLUE for v in s]
ax.hlines(y,0,s,color=cols,alpha=.7,lw=1); ax.scatter(s,y,s=9,color=cols,edgecolor='none')
ax.axvline(0,color=DARK,lw=.8)
import textwrap as _tw
_ylab=[_tw.fill(s.index[0].split('_')[0],16), _tw.fill(s.index[-1].split('_')[0],16)]
ax.set_yticks([0, len(s)-1]); ax.set_yticklabels(_ylab, fontsize=7.2)
ax.set_xlabel('cons_disc gain vs PCA32 km'); ax.set_title('25/27 positive', loc='left')
clean_ticks(ax); panel_label(ax,'c')
fig.tight_layout(w_pad=2.0); save(fig,'topomscl_fig2_gold_performance')

# ---------------------------------------------------------------- Fig. 3
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.55), gridspec_kw={'width_ratios':[1.0,1.0,1.1,1.1]})
ax=axs[0]
steps=[0.0890,0.0084,0.1046]
cum=np.cumsum([0.3259]+steps)
labels=['PCA32','repr.','cons.','routing']
ax.plot(range(4),cum,'o-',color=BLUE,lw=1.4,markersize=4)
for i,v in enumerate(cum):
    if i==0: ax.text(i+0.06,v-.026,f'{v:.3f}',ha='left',va='top',fontsize=7.3)
    elif i==2: ax.text(i,v-.026,f'{v:.3f}',ha='center',va='top',fontsize=7.3)
    else: ax.text(i,v+.018,f'{v:.3f}',ha='center',fontsize=7.3)
ax.set_xticks(range(4)); ax.set_xticklabels(labels,rotation=35,ha='right',fontsize=7.3)
ax.set_ylabel('ARI (mixed readouts)'); ax.set_ylim(.28,.57); clean_ticks(ax); panel_label(ax,'a')
ax=axs[1]
metrics=['km','spec','disc']
phase=[.3668,.3849,.3842]; guided=[.4150,.4326,.4233]
x=np.arange(3); w=.35
ax.bar(x-w/2,phase,w,label='phase-only',color=LIGHT_GREY)
ax.bar(x+w/2,guided,w,label='direction-guided',color=BLUE)
ax.set_xticks(x); ax.set_xticklabels(metrics,rotation=25,ha='right',fontsize=7.2); ax.set_ylim(.30,.53); ax.set_ylabel('ARI')
ax.legend(frameon=False,loc='upper left',fontsize=7.2,handlelength=0.9,borderaxespad=0.2,labelspacing=0.2); clean_ticks(ax); panel_label(ax,'b')
ax.set_title('p ≤ 0.016', loc='right', fontsize=8.2, pad=1)
ax=axs[2]
eff=[-.1050,+.1225]; ax.bar([0,1],eff,color=[RED,GREEN],width=.55)
ax.axhline(0,color=DARK,lw=.8); ax.set_xticks([0,1]); ax.set_xticklabels(['failure-\nprone\n(n=8)','control\n(n=3)'], fontsize=7.4)
ax.set_ylabel('effect of removing\nNeighborHead (km)')
ax.set_ylim(-.16,.18); clean_ticks(ax); panel_label(ax,'c')
ax.text(0,eff[0]-.02,'−0.1050',ha='center',va='top',fontsize=8); ax.text(1,eff[1]+.01,'+0.1225',ha='center',fontsize=8)
ax=axs[3]
scores=route['pc2_sil'].sort_values(); y=np.arange(len(scores))
cols=['#c9daf4' if v>.51 else ORANGE for v in scores]
ax.scatter(scores,y,s=13,color=cols,edgecolor='none')
ax.axvline(.51,color=RED,ls='--',lw=1)
ax.axvspan(.5019,.5134,color='#ffd7a3',alpha=.95,zorder=0)
ax.axvline(.5019,color='#f2a65a',ls=':',lw=.7); ax.axvline(.5134,color='#f2a65a',ls=':',lw=.7)
ax.set_xlim(.36,.68); ax.set_yticks([]); ax.set_xlabel('pc2_sil'); ax.set_ylabel('27 gold datasets')
clean_ticks(ax); panel_label(ax,'d')
ax.text(.513,.76,'τ=0.51\nstability\ninterval',fontsize=7.6)
fig.tight_layout(w_pad=2.4); save(fig,'topomscl_fig3_mechanism')
if '--fig3only' in _sys.argv:
    raise SystemExit(0)

# ---------------------------------------------------------------- Fig. 4
fig, ax = plt.subplots(figsize=(6.2,3.0))
metrics=['1−HIM','pseudotime\ncorrelation','milestone $F_1$','branch $F_1$']
# exact mean correlation is 0.4945; add 1e-9 so three-decimal half-up display is 0.495
topo=[.8495,.494500001,.5695,.7224]; sling=[.5990,.3289,.4593,.5957]; pca=[.7818,.3589,.4641,.5234]
x=np.arange(4); w=.25
ax.bar(x-w,topo,w,label='topoMSCL',color=BLUE)
ax.bar(x,sling,w,label='Slingshot',color=ORANGE)
ax.bar(x+w,pca,w,label='PCA32',color=LIGHT_GREY)
ax.set_xticks(x); ax.set_xticklabels(metrics); ax.set_ylabel('mean score'); ax.set_ylim(0,1.0)
ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.14),labels=['topoMSCL (oracle flow-tree)','Slingshot','PCA32 (MST)'])
for i,v in enumerate(topo): ax.text(i-w,v+.025,f'{v:.3f}',ha='center',fontsize=7)
for i,v in enumerate(sling): ax.text(i,v+.025,f'{v:.3f}',ha='center',fontsize=7)
for i,v in enumerate(pca): ax.text(i+w,v+.025,f'{v:.3f}',ha='center',fontsize=7)
clean_ticks(ax)
ax.text(.98,.96,'topoMSCL vs Slingshot: 1−HIM $p=9.8\\times10^{-6}$; correlation $p=5.4\\times10^{-5}$\nmilestone $F_1$: $p=0.016$; branch $F_1$: $p=0.073$',transform=ax.transAxes,fontsize=7.4,va='top',ha='right')
fig.tight_layout(); save(fig,'topomscl_fig4_trajectory_comparison')

# ---------------------------------------------------------------- Fig. 5
fig, axs = plt.subplots(1,4,figsize=(7.2,2.65),gridspec_kw={'width_ratios':[.85,.95,1.3,.85]})
ax=axs[0]
vals=[.2975,.3289,.3156,.5759,.6826,.6403]
labels=['km','sp','di']*2
cols=[BLUE]*3+[GREEN]*3
ax.bar(range(6),vals,color=cols,width=.68)
ax.set_xticks(range(6)); ax.set_xticklabels(labels,fontsize=7.2)
ax.set_ylim(0,.88); ax.set_ylabel('ARI')
ax.text(1.0,.83,'Paul15',ha='center',fontsize=8); ax.text(4.0,.83,'CD8',ha='center',fontsize=8)
clean_ticks(ax); panel_label(ax,'a')
ax=axs[1]
tops=['branch','converge','loop']; g27=[.5442,.2461,.3749]; pca25=[.5109,.2607,.3948]
x=np.arange(3); w=.34
ax.bar(x-w/2,g27,w,label='g27s10',color=BLUE); ax.bar(x+w/2,pca25,w,label='PCA32',color=LIGHT_GREY)
ax.set_xticks(x); ax.set_xticklabels(tops,rotation=20,ha='right',fontsize=7.6); ax.set_ylabel('km ARI'); ax.set_ylim(0,.67)
ax.legend(frameon=False,fontsize=7.2,loc='upper center',ncol=2,handlelength=0.55,columnspacing=0.5,borderaxespad=0.15); clean_ticks(ax); panel_label(ax,'b')
ax=axs[2]
ext=pd.read_csv(OUT/'external_validation_real_extended.csv')
gap=ext[['dataset','rule_gap_to_best_km']].sort_values('rule_gap_to_best_km')
y=np.arange(len(gap)); v=gap['rule_gap_to_best_km'].values
cols=[BLUE if abs(x)<=.005 else RED for x in v]
ax.hlines(y,0,v,color=cols,lw=1); ax.scatter(v,y,s=11,color=cols,edgecolor='none')
ax.axvline(0,color=DARK,lw=.8); ax.axvline(-.005,color=GREY,ls=':',lw=.8)
ax.set_yticks([]); ax.set_xlabel('routed − oracle best (km)')
ax.set_xlim(-.25,.03); clean_ticks(ax); panel_label(ax,'c')
ax=axs[3]
counts=[4,5,3,4,6,4]
pos=np.array([0,1,2,4,5,6])
ax.bar(pos,counts,color=[BLUE]*3+[ORANGE]*3,width=.65)
ax.set_xticks(pos); ax.set_xticklabels(['km','sp','di']*2,rotation=45,ha='right',fontsize=7.1)
ax.set_xlim(-.65,6.65); ax.set_ylim(0,12); ax.set_ylabel('datasets')
ax.text(1,9.2,'exact\nbest',ha='center',va='center',fontsize=7.6,color=BLUE)
ax.text(5,11.2,'within\n0.005',ha='center',va='center',fontsize=7.6,color=ORANGE)
clean_ticks(ax); panel_label(ax,'d')
fig.tight_layout(w_pad=1.8); save(fig,'topomscl_fig5_external_validation')

# ---------------------------------------------------------------- Fig. 6
gpa_sum=pd.read_csv(OUT/'gpa_readout_summary.csv')
fig,axs=plt.subplots(1,3,figsize=(7.0,2.55))
ax=axs[0]
labels=['protocol','pa1e4all\nrouted','g27s10\nrouted','nh0all','g27s10']
base=[.4784,.5094,.3917,.4355,.4150]; new=[.5369,.5958,.3823,.5115,.4260]
x=np.arange(5); w=.34
ax.bar(x-w/2,base,w,label='seed-wise',color=LIGHT_GREY); ax.bar(x+w/2,new,w,label='GPA mean',color=BLUE)
ax.set_xticks(x); ax.set_xticklabels(labels,rotation=52,ha='right',fontsize=7.6); ax.set_ylim(.34,.65); ax.set_ylabel('km ARI')
ax.legend(frameon=False,loc='upper right',fontsize=7.2,handlelength=0.8); clean_ticks(ax); panel_label(ax,'a')
ax=axs[1]
abl=['naive','random\nrot.','GPA\nrot.','GPA\nrot.+scale','GPA\n+std.']
vals=[.4363,.4650,.5120,.5115,.5045]
ax.bar(range(5),vals,color=[LIGHT_GREY,LIGHT_GREY,LIGHT_BLUE,BLUE,GREEN],width=.62)
ax.axhline(.4355,color=DARK,ls='--',lw=.8)
ax.set_xticks(range(5)); ax.set_xticklabels(abl,rotation=30,ha='right',fontsize=6.9); ax.set_ylim(.40,.55); ax.set_ylabel('nh0all km ARI')
clean_ticks(ax); panel_label(ax,'b')
ax=axs[2]
labels=['Paul15','CD8']; before=[.2975,.5759]; after=[.3241,.6316]
x=np.arange(2); w=.32
ax.bar(x-w/2,before,w,label='seed-wise',color=LIGHT_GREY); ax.bar(x+w/2,after,w,label='GPA mean',color=BLUE)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(.2,.7); ax.set_ylabel('km ARI')
for i,(a,b) in enumerate(zip(before,after)): ax.text(i,b+.02,f'+{b-a:.4f}',ha='center',fontsize=8.2)
clean_ticks(ax); panel_label(ax,'c')
fig.tight_layout(w_pad=1.5); save(fig,'topomscl_fig6_gpa_readout')
if '--fig56only' in _sys.argv:
    raise SystemExit(0)

# ---------------------------------------------------------------- Supplementary figures
# S1: threshold score distribution and wins
fig,axs=plt.subplots(1,2,figsize=(6.5,2.5))
ax=axs[0]
scores=route['pc2_sil'].sort_values(); ax.hist(scores,bins=np.arange(.35,.70,.025),color=LIGHT_BLUE,edgecolor='white')
ax.axvline(.51,color=RED,ls='--'); ax.axvspan(.5019,.5134,color='#ffe6cc',alpha=.6)
ax.set_xlabel('pc2_sil'); ax.set_ylabel('datasets'); clean_ticks(ax); panel_label(ax,'a')
ax=axs[1]
vals=[25,26,23,23]
ax.bar(range(4),vals,color=BLUE)
ax.set_xticks(range(4)); ax.set_xticklabels(['routed\ndisc','routed+override\ndisc','LOOCV\ndisc','LOOCV\nspec'],rotation=38,ha='right')
ax.set_ylim(0,27); ax.set_ylabel('wins / 27'); clean_ticks(ax); panel_label(ax,'b')
fig.tight_layout(); save(fig,'topomscl_supp_fig1_threshold')

# S2 k sensitivity
fig,ax=plt.subplots(figsize=(3.2,2.5))
ks=['k−1','k','k+1']; vals=[.4608,.5279,.4568]
ax.bar(range(3),vals,color=[ORANGE,BLUE,ORANGE],width=.6)
ax.set_xticks(range(3)); ax.set_xticklabels(ks); ax.set_ylabel('routed cons_disc'); ax.set_ylim(.40,.57)
for i,v in enumerate(vals): ax.text(i,v+.008,f'{v:.4f}',ha='center')
clean_ticks(ax)
fig.tight_layout(); save(fig,'topomscl_supp_fig2_k_sensitivity')

# S3 direction perturbation
conds=['none','flip','noise 0.1','noise 0.3','noise 0.6','shuffle']
km=[.4476,.4692,.4567,.4522,.4410,.4207]
spec=[.4744,.4748,.4756,.4328,.4499,.4458]
disc=[.4558,.4629,.4715,.4363,.4408,.4431]
fig,ax=plt.subplots(figsize=(5.2,2.8))
x=np.arange(6)
ax.plot(x,km,'o-',label='km',color=BLUE); ax.plot(x,spec,'s-',label='cons_spec',color=ORANGE); ax.plot(x,disc,'^-',label='cons_disc',color=GREEN)
ax.set_xticks(x); ax.set_xticklabels(conds,rotation=30,ha='right'); ax.set_ylabel('mean ARI (8 datasets)'); ax.set_ylim(.40,.49)
ax.legend(frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(0.5,1.0)); clean_ticks(ax)
fig.tight_layout(); save(fig,'topomscl_supp_fig3_direction_robustness')
if '--s3only' in _sys.argv:
    raise SystemExit(0)

# S4 sparse consensus
fig,axs=plt.subplots(1,2,figsize=(5.4,2.5))
N=[3000,10000,30000]; sparse_mb=[182.3,245.6,426.4]; dense_mb=[484.5,3687.3,31341.3]
st=[1.49,5.58,32.1]; dt=[2.7,41.81,554.0]
ax=axs[0]; x=np.arange(3); w=.34
ax.bar(x-w/2,sparse_mb,w,label='sparse m=15',color=BLUE); ax.bar(x+w/2,dense_mb,w,label='dense',color=LIGHT_GREY)
ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(['3k','10k','30k']); ax.set_ylabel('peak memory (MB, log)')
ax.legend(frameon=False); clean_ticks(ax); panel_label(ax,'a')
ax=axs[1]
ax.bar(x-w/2,st,w,label='sparse m=15',color=BLUE); ax.bar(x+w/2,dt,w,label='dense',color=LIGHT_GREY)
ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(['3k','10k','30k']); ax.set_ylabel('runtime (s, log)')
clean_ticks(ax); panel_label(ax,'b')
fig.tight_layout(); save(fig,'topomscl_supp_fig4_sparse_consensus')

# S5 negative training candidates
s5=pd.read_csv(OUT/'g27_gold_opt_summary.csv')
s5=s5.set_index('cfg')
order=['c0','xl2','xl2c0','zsl2','g05','g20']
vals=[s5.loc[c,'cons_disc_delta'] for c in order if c in s5.index]
labs=[c for c in order if c in s5.index]
fig,ax=plt.subplots(figsize=(4.2,2.5))
ax.bar(range(len(vals)),vals,color=[RED if v<0 else BLUE for v in vals],width=.6)
ax.axhline(0,color=DARK,lw=.8); ax.set_xticks(range(len(vals))); ax.set_xticklabels(labs,rotation=35,ha='right')
ax.set_ylabel('Δ cons_disc vs g27s10'); clean_ticks(ax)
fig.tight_layout(); save(fig,'topomscl_supp_fig5_training_candidates')

# S6 GPA ablation nh0/g27
fig,ax=plt.subplots(figsize=(4.8,2.5))
labs=['naive','random rot.','rotation','rotation+scale','standardized']
nh0=[.4363,.4650,.5120,.5115,.5045]; g27=[.4025,.4043,.4263,.4260,.4417]
x=np.arange(5); w=.34
ax.bar(x-w/2,nh0,w,label='nh0all',color=BLUE); ax.bar(x+w/2,g27,w,label='g27s10',color=ORANGE)
ax.set_xticks(x); ax.set_xticklabels(labs,rotation=35,ha='right'); ax.set_ylabel('km ARI'); ax.set_ylim(.36,.53)
ax.legend(frameon=False); clean_ticks(ax)
fig.tight_layout(); save(fig,'topomscl_supp_fig6_gpa_ablation')

# S7 macrophage blocks
fig,ax=plt.subplots(figsize=(4.5,2.5))
blocks=['new 0–9','old 0–9','10–19','20–29','pooled\n0–29']
vals=[.522,.551,.558,.495,.535]
ax.bar(range(5),vals,color=[LIGHT_BLUE]*3+[ORANGE,BLUE],width=.6)
ax.axhline(.4978,color=RED,ls='--',lw=.9,label='PCA same readout')
ax.set_xticks(range(5)); ax.set_xticklabels(blocks,rotation=30,ha='right'); ax.set_ylabel('consensus ARI'); ax.set_ylim(.45,.58)
ax.legend(frameon=False,loc='upper left'); clean_ticks(ax)
fig.tight_layout(); save(fig,'topomscl_supp_fig7_smalln_override')

# S8 multi-restart consensus
fig,ax=plt.subplots(figsize=(4.2,2.5))
labels=['10','20','50','100']; spec=[-0.0023,-0.0122,-0.0052,-0.0068]
ax.bar(range(4),spec,color=[BLUE,ORANGE,ORANGE,ORANGE],width=.6)
ax.axhline(0,color=DARK,lw=.8); ax.set_xticks(range(4)); ax.set_xticklabels(labels)
ax.set_xlabel('number of KMeans label sets'); ax.set_ylabel('Δ cons_disc'); ax.set_ylim(-.025,.004)
clean_ticks(ax)
fig.tight_layout(); save(fig,'topomscl_supp_fig8_restart_consensus')

# ---- S9: gold-matched dynverse silver cohort ----------------------------
_sd = OUT / 'silver20_dpt.csv'; _sc = OUT / 'silver20_disc.csv'
if _sd.exists() and _sc.exists():
    dpt = pd.read_csv(_sd); dsc = pd.read_csv(_sc)
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.45), gridspec_kw={'width_ratios':[1.0, 1.15, 1.05, 1.05]})
    rng = np.random.RandomState(0)
    ax = axs[0]
    ax.scatter(route['pc2_sil'], rng.uniform(-.16, .16, len(route)), s=11, color=ORANGE, alpha=.85, edgecolor='none')
    ax.scatter(dpt['pc2_sil'], 1 + rng.uniform(-.16, .16, len(dpt)), s=11, color=BLUE, alpha=.85, edgecolor='none')
    ax.axvline(.51, color=RED, ls='--', lw=1)
    ax.set_yticks([0, 1]); ax.set_yticklabels(['27 gold', '20 silver'], fontsize=7.6)
    ax.set_xlabel('pc2_sil'); ax.set_xlim(.33, .76); ax.set_ylim(-.45, 1.45)
    ax.grid(axis='x', color='#e7eaef', lw=.7); ax.tick_params(direction='out', length=3, width=.8)
    panel_label(ax, 'a')
    ax = axs[1]
    def _cnt(df, m):
        V = df[[f'{c}_{m}' for c in ['g27s10', 'nh0all', 'pa1e4all']]]
        best = V.idxmax(axis=1).str.replace('_' + m, '', regex=False)
        return int((best.values == df['route'].values).sum())
    vals = [_cnt(dpt, 'km'), _cnt(dpt, 'cons_spec'), _cnt(dpt, 'cons_disc'),
            _cnt(dsc, 'km'), _cnt(dsc, 'cons_spec'), _cnt(dsc, 'cons_disc')]
    cols = [BLUE] * 3 + [ORANGE] * 3
    ax.bar(range(6), vals, color=cols, width=.66)
    ax.axhline(14, color=RED, ls='--', lw=.9)
    ax.text(5.45, 15.3, 'gate 14/20', color=RED, fontsize=7.0, ha='right')
    for i, v in enumerate(vals):
        ax.text(i, v + .35, str(v), ha='center', fontsize=7.2)
    ax.set_xticks(range(6)); ax.set_xticklabels(['km', 'spec', 'disc'] * 2, fontsize=7.2, rotation=45, ha='right')
    ax.set_ylim(0, 20); ax.set_ylabel('exact selections / 20')
    clean_ticks(ax); panel_label(ax, 'b')
    ax = axs[2]
    names = ['routed', 'g27s10', 'oracle', 'PCA32']
    v1 = [dpt['routed_km'].mean(), dpt['g27s10_km'].mean(), dpt['oracle_km'].mean(), dpt['pca_km'].mean()]
    v2 = [dsc['routed_km'].mean(), dsc['g27s10_km'].mean(), dsc['oracle_km'].mean(), dsc['pca_km'].mean()]
    x = np.arange(4); w = .34
    ax.bar(x - w/2, v1, w, color=BLUE, label='continuous')
    ax.bar(x + w/2, v2, w, color='#f6c99c', label='discrete')
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha='right', fontsize=7.4)
    ax.set_ylim(0, .68); ax.set_ylabel('mean km ARI')
    ax.legend(frameon=False, fontsize=7.0, loc='upper left', handlelength=.8, borderaxespad=.1, labelspacing=.2)
    clean_ticks(ax); panel_label(ax, 'c')
    ax = axs[3]
    ccol = [BLUE if r == 'g27s10' else ORANGE for r in dpt['route']]
    ax.scatter(dpt['pca_km'], dpt['routed_km'], s=14, c=ccol, alpha=.9, edgecolor='none')
    ax.plot([0, 1], [0, 1], color=GREY, ls='--', lw=.8)
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.set_xlabel('PCA32 km ARI'); ax.set_ylabel('routed km ARI')
    _nwin = int((dpt['routed_km'] > dpt['pca_km']).sum())
    ax.text(.97, .05, f'{_nwin}/20 above diagonal', transform=ax.transAxes, fontsize=7.2, ha='right', va='bottom', bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=1.2))
    ax.scatter([], [], s=14, color=BLUE, label='g27s10 route')
    ax.scatter([], [], s=14, color=ORANGE, label='pa1e4all route')
    ax.legend(frameon=False, fontsize=7.0, loc='upper left', handletextpad=.3,
              borderaxespad=.15, labelspacing=.2)
    clean_ticks(ax); panel_label(ax, 'd')
    fig.tight_layout(w_pad=1.6); save(fig, 'topomscl_supp_fig9_silver')

# ---- S10: composition-matched silver cohort (30 datasets) -------------
_sd30 = OUT / 'silver30_dpt.csv'
_sc30 = OUT / 'silver30_disc.csv'
if _sd30.exists() and _sc30.exists():
    dpt30 = pd.read_csv(_sd30)
    disc30 = pd.read_csv(_sc30)
    gold = pd.read_csv(OUT / 'route_main_table.csv')
    CFG30 = ['g27s10', 'nh0all', 'pa1e4all']
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.45),
                            gridspec_kw={'width_ratios': [1.05, 1.18, 1.0]})

    ax = axs[0]
    vals = [int(dpt30['hit_km'].sum()), int(dpt30['hit_cons_spec'].sum()),
            int(dpt30['hit_cons_disc'].sum()), int(disc30['hit_km'].sum()),
            int(disc30['hit_cons_spec'].sum()), int(disc30['hit_cons_disc'].sum())]
    ax.bar(range(6), vals, color=[BLUE] * 3 + [ORANGE] * 3, width=.66)
    ax.bar(0, 0, color=BLUE, label='continuous')
    ax.bar(0, 0, color=ORANGE, label='gold-style')
    ax.legend(frameon=False, fontsize=7.0, loc='upper left', handlelength=.9,
              borderaxespad=.1, labelspacing=.2)
    ax.axhline(21, color=RED, ls='--', lw=.9)
    ax.text(5.45, 21.6, 'gate 21/30', color=RED, fontsize=7.0, ha='right')
    for i, v in enumerate(vals):
        ax.text(i, v + .45, str(v), ha='center', fontsize=7.2)
    ax.set_xticks(range(6))
    ax.set_xticklabels(['km', 'spec', 'disc'] * 2, fontsize=7.2, rotation=45, ha='right')
    ax.set_ylim(0, 26)
    ax.set_ylabel('exact selections / 30')
    clean_ticks(ax); panel_label(ax, 'a')

    ax = axs[1]
    def _best_dist(df, colnames):
        V = df[colnames].copy()
        V.columns = CFG30
        return V.idxmax(axis=1)
    g_best = _best_dist(gold, [c + '_ari_km' for c in CFG30])
    s_best = _best_dist(disc30, [c + '_km' for c in CFG30])
    g_low = gold['pc2_sil'] <= 0.51
    s_low = disc30['pc2_sil'] <= 0.51
    gv = [float((g_best[g_low] == c).mean() * 100) for c in CFG30]
    sv = [float((s_best[s_low] == c).mean() * 100) for c in CFG30]
    x = np.arange(3); w = .36
    ax.bar(x - w / 2, gv, w, color=DARK, label='27 gold (n=19 low)')
    ax.bar(x + w / 2, sv, w, color='#f6c99c', label='30 silver (n=21 low)')
    for i, (a, b) in enumerate(zip(gv, sv)):
        ax.text(i - w / 2, a + 1.2, f'{a:.0f}', ha='center', fontsize=7.0)
        ax.text(i + w / 2, b + 1.2, f'{b:.0f}', ha='center', fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(CFG30, fontsize=7.4)
    ax.set_ylim(0, 72)
    ax.set_ylabel('low-score datasets where\nconfiguration is oracle-best (%)')
    ax.legend(frameon=False, fontsize=7.0, loc='upper right', handlelength=.9,
              borderaxespad=.1, labelspacing=.2)
    clean_ticks(ax); panel_label(ax, 'b')

    ax = axs[2]
    cmap = {'g27s10': BLUE, 'nh0all': GREEN, 'pa1e4all': ORANGE}
    for route_name, col in cmap.items():
        s = disc30[disc30['route'] == route_name]
        ax.scatter(s['oracle_km'], s['routed_km'], s=14, color=col, alpha=.9,
                   edgecolor='none', label=route_name)
    ax.plot([0, 1], [0, 1], color=GREY, ls='--', lw=.8)
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.set_xlabel('oracle km ARI'); ax.set_ylabel('routed km ARI')
    ax.text(.03, .96, 'gold-style field', transform=ax.transAxes, fontsize=7.0, va='top')
    _nwin = int((disc30['routed_km'] >= disc30['oracle_km'] - 0.005).sum())
    ax.text(.03, .88, f'{_nwin}/30 within 0.005', transform=ax.transAxes, fontsize=7.0, va='top')
    ax.legend(frameon=False, fontsize=7.0, loc='lower right', handlelength=.7,
              borderaxespad=.15, labelspacing=.15, title='route', title_fontsize=7.0)
    clean_ticks(ax); panel_label(ax, 'c')

    fig.tight_layout(w_pad=1.5)
    save(fig, 'topomscl_supp_fig10_silver30')

print(f'Generated figures in {FIG}')
