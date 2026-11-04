"""Low-order certificate: affine fields and the same complete-event channel.
Compare global vs per-cohort contamination sets in both clock and field LPs.
This is an explicitly declared model class, not selected real-field coverage.
"""
from common import *
import re
source=(B/'certify_global.py').read_text(encoding='utf-8')
source=source.replace("row=np.zeros(nv);row[:2]=-np.array(ng);add(row,alpha*N-sum(ng))\n+","") if False else source
source=re.sub(r"(?m)^ row=np.zeros\(nv\);row\[:2\]=-np.array\(ng\);add\(row,alpha\*N-sum\(ng\)\)$", " if not independent:\n  row=np.zeros(nv);row[:2]=-np.array(ng);add(row,alpha*N-sum(ng))",source)
old="gb=np.array([[(QW[:,None]*PBI*(bn==j)[:,None]*(AI==k)[:,None]).sum(0) for k in range(7)] for j in range(4)]).transpose(0,2,1)"
new="gb=np.array([[(QW[:,None]*PBI*(bn==j)[:,None]*([np.ones_like(QU),2*QU-1][k])[:,None]).sum(0) for k in range(2)] for j in range(4)]).transpose(0,2,1)"
assert old in source
source=source.replace(old,new).replace('np.zeros((10,28))','np.zeros((10,8))')
source=source.replace('G=2;D=7;nv=2+8+7+56+20;ci=10;vi=17;qi=73','G=2;D=2;nv=2+8+2+16+20;ci=10;vi=12;qi=28')
source=source.replace('vg=vi+28*g','vg=vi+8*g').replace('row[vg:vg+28]','row[vg:vg+8]')
source=source.replace('cl,ch=-.7,.7','cl,ch=-.35,.35').replace('-.7*ul,-.7*uh','-.35*ul,-.35*uh').replace('.7*ul,.7*uh','.35*ul,.35*uh').replace('[(-.7,.7)]*D','[(-.35,.35)]*D').replace('max(-.7,l),min(.7,-h)','max(-.35,l),min(.35,-h)')
source=source.replace("family='seven constant atoms, Bernstein-3 time densities, bounded raw escape branch, no measurement noise'","family='predeclared affine field with coefficients[-.35,.35], Bernstein-3 densities, raw escape channel, no measurement noise'")
source=source.replace("coef=np.array([.22,-.15,.3,-.27,.1,.42,-.12])","coef=np.array([.15,.25])")
source=source.replace("begin_run('global_outer_LP'","begin_run('global_outer_LP_low_order'")
exec(compile(source,str(B/'certify_global_low_order.py'),'exec'),{'__name__':'__main__','__file__':str(B/'certify_global_low_order.py')})
