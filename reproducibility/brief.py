"""Regenerate the three-page technical brief from the frozen study. ReportLab 4.4.10."""
import csv
from pathlib import Path
import textwrap, sys
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth

root = Path(__file__).resolve().parents[1]
dest = Path(sys.argv[1]).resolve()
if dest.exists() or dest.is_relative_to(root):
    raise ValueError('Supply a fresh output PDF path outside the checkout')
def rows(name):
    with (root/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
z=rows('context_scaling/findings/joint_vs.csv')
s=rows('context_scaling/findings/savings.csv')
L=(512,1024,2048,4096,8192,16384)
def series(method):
    return [next(float(r['ppl_change'])*100 for r in z if r['domain']=='book' and int(r['L'])==l
                 and r['tag']=='F100' and r['comparison']==method) for l in L]
time=[r for r in s if r['cost']=='train_total']
assert len(time)==48 and len([x for x in time if x['S']])==25 and max(float(x['S']) for x in time if x['S'])<0
W,H=612,820
c=canvas.Canvas(str(dest),pagesize=(W,H),invariant=1,pageCompression=1)
c.setTitle('The price of a partial observation | SCPmath Cost-Aware Learning')
c.setAuthor('SCPmath-Cost-Aware-Learning contributors')
c.setSubject('Technical brief, v1.0.0. Estimation under costs and matched-quality training.')
ink='#102C3B';green='#006B62';orange='#AC4027';muted='#455F69';rule='#CBD9D9';paper='#F8F8F4';pale='#E4F1ED'
b='Helvetica-Bold';r='Helvetica';t='Times-Roman';tb='Times-Bold'
GH='https://github.com/Science-Frontier-Organization/SCPmath-Cost-Aware-Learning/blob/v1.0.0/'
HF='https://huggingface.co/datasets/FishelKET/SCPmath-Cost-Aware-Learning-Artifacts/tree/v1.0.0'
def label(x,y,txt,sz=11,font=r,col=ink,align='left'):
    c.setFillColor(HexColor(col));c.setFont(font,sz)
    assert x+stringWidth(txt,font,sz)*(1 if align=='left' else .5 if align=='centre' else 0)<W-12,(txt,x)
    getattr(c,{'left':'drawString','right':'drawRightString','centre':'drawCentredString'}[align])(x,H-y,txt)
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,H-y-h,w,h,stroke=0,fill=1)
def line(x,y,u,v,col=rule,width=.8):
    c.setStrokeColor(HexColor(col));c.setLineWidth(width);c.line(x,H-y,u,H-v)
def body(x,y,w,txt,sz=11.5,lh=16,col=muted,font=r):
    ln=''
    for word in txt.split():
        frag=(ln+' '+word).strip()
        if stringWidth(frag,font,sz)>w:
            label(x,y,ln,sz,font,col);y+=lh;ln=word
        else:ln=frag
    if ln:label(x,y,ln,sz,font,col)
    return y
def link(x,y,txt,url):
    label(x,y,txt,9,b,green)
    w=stringWidth(txt,b,9)
    line(x,y+2,x+w,y+2,green,.5)
    c.linkURL(url,(x,H-y-3,x+w,H-y+11),relative=0,thickness=0)
def page(n,section):
    rect(0,0,W,H,paper);rect(0,0,W,6,green)
    label(44,38,'SCPmath',14,b);label(120,38,'COST-AWARE LEARNING    /    TECHNICAL BRIEF',9,b,muted)
    label(568,38,section,9,b,green,'right');line(44,52,568,52)
    line(44,772,568,772)
    label(44,794,'VERSION 1.0.0     /     27 DECEMBER 2026',8.4,b,muted)
    link(308,794,'Audit guide',GH+'AUDIT_GUIDE.md');link(396,794,'Data and manifests',HF)
    label(568,794,f'{n:02}   /   03',9,b,ink,'right')
def sub(y,txt):label(44,y,txt,18,tb)
def finish():c.showPage()
page(1,'01    /    EVIDENCE')
label(44,98,'The price of a partial observation',33,tb)
assert body(44,131,510,'A learner can pay for a short prefix and decide how often to buy the rest. Can that reduce the total cost of reaching a quality target?',16,20,green,t)<185
rect(44,178,524,91,ink)
label(58,201,'FINDING     /     MATCHED QUALITY',9,b,'#90D8C5')
body(58,226,490,'The training studies established no reliable saving against the strongest eligible alternatives. Fixed-gradient gains survived in narrower comparisons.',14.5,17,'#FFFFFF',t)
sub(309,'The comparison changes the answer')
for x,main,cap,col in [(44,'5.96%','CPU time saved with a reused plan',green),(229,'-14.46%','CPU saving at 5% tolerance',orange),(410,'0 of 48','Positive savings established',ink)]:
    label(x,352,main,26,tb,col);label(x,372,cap,9.3,r,muted)
line(44,390,568,390)
def item(y,head,txt):
    label(44,y,head,10.3,b,green)
    return body(168,y,400,txt,11.1,15.6)
assert item(415,'Fixed model state','Two policies reduced empirical gradient MSE by 7.86% and 16.33% against equally budgeted complete draws. With a reused plan, CPU time fell 2.24% [1.39, 3.08] and 5.96% [5.37, 6.55].')<476
assert item(491,'Independent training','In the 512-position study, joint versus fixed had worst deterioration of 2.662% [1.924, 3.400]. Only 5% tolerance passed. The CPU saving was -14.46% [-24.06, -13.21]. GPU quality runs were separate.')<551
assert item(568,'Length study','At six lengths, two domains and four margins, 25 cases had qualifying points on both sides. In all 25, a baseline cost less in training time and matrix operations. In 23 cases no joint point qualified.')<631
line(44,642,568,642)
sub(675,'What a team can check today')
body(44,699,507,'Rebuild the cost comparisons from paired seeds, inspect the full-gradient counterexample and replay five certificate families. These checks require no training. Reported intervals and denominators follow each study’s own design.',11.2,15)
link(44,754,'Study outcomes and source tables',GH+'RESEARCH_STATUS.md')
link(278,754,'Reproduction steps',GH+'REPRODUCIBILITY.md')
finish()
page(2,'02    /    THEORY')
label(44,95,'When the remainder is worth buying',30,tb)
assert body(44,124,521,'The Xiao–Huang manuscript concerns a scalar mean under informative costs. Seeing lengths or purchasing prefixes changes the available information. The vector comparison below fixes the model state.',12,16)<165
rect(44,183,524,144,pale)
label(58,204,'TWO-STAGE CRITERION     /     EXPECTED PRICE TIMES VARIANCE',9,b,green)
label(58,237,'R / V  <  1 - a',24,tb)
body(215,221,335,'R is the mean squared residual of a paid prefix predictor X. V is the full gradient variance trace. The prefix costs a fraction a of the full price.',10.8,14.6)
line(58,265,551,265,'#BCD8CE')
assert body(58,284,487,'Buy the residual G - X with independent probability q and add it to X with weight 1/q. Some q below one strictly improves on full i.i.d. sampling exactly under this inequality. The criterion excludes optimiser dynamics and hard stopping.',10.8,14.5)<319
sub(367,'Three results for independent mathematical review')
def review(y,n,title,txt,target):
    label(44,y,n,14,b,green);label(83,y,title,14,b)
    assert body(83,y+22,482,txt,11,15)<y+86
    link(83,y+94,'Read the argument and prior-work checks',GH+target)
review(401,'01','Finite-batch marginal calibration','Jointly choosing coefficients across sampled plans can change the critical batch size. On the fixed catalogue the first winning sizes are 2, 5 and 4 for the specified noise and grid choices. The complete competitor can choose any batch size. The numerical bounds depend on the working covariance model.','theory/finite-batch.md')
review(521,'02','Arbitrarily many efficiency reversals','Integer leftovers make a hard cap different from an expected price. A sparse-stopping, compound-Poisson limit yields arbitrarily many switches across a family of finite budgets. The effect can be very small. The construction gives no guarantee of useful training gains.','theory/reversals.md')
review(641,'03','Local minimax prediction on paid trees','With a finite tree, interior laws and non-replicable prefixes, a proposed bound prices information along reachable paths. A zero-count fallback can introduce bias. The §32 erratum controls this on an exponentially rare event for a fixed positive design perturbation. Priority remains open.','theory/local-minimax.md')
finish()
page(3,'03    /    LENGTH')
label(44,95,'Longer inputs, changing comparisons',30,tb)
body(44,121,517,'At a common nominal matrix-compute cap, the joint method beat batch one on books. Fixed truncation kept the lower perplexity at every length.',12,16)
rect(44,163,524,287,'#FFFFFF')
label(59,185,'BOOKS     /     PERPLEXITY CHANGE AT THE F100 CAP',9,b,muted)
for x,col,txt in [(60,orange,'Joint relative to fixed truncation'),(306,green,'Joint relative to batch one')]:
    line(x,205,x+16,205,col,2.4);label(x+22,208,txt,9.4,b,col)
X=lambda i:108+85*i
Y=lambda v:319-9.1*v
for v in (8,4,0,-4,-8):
    y=Y(v);line(95,y,547,y,muted if not v else rule,1 if not v else .5)
    label(86,y+3,f'{v:+}%' if v else '0%',9,r,muted,'right')
for method,col,dy in [('fixed',orange,-11),('thin',green,18)]:
    vals=series(method)
    for i,v in enumerate(vals):
        x,y=X(i),Y(v)
        if i:line(X(i-1),Y(vals[i-1]),x,y,col,2.1)
        c.setFillColor(HexColor(col));c.circle(x,H-y,3.2,fill=1,stroke=0)
        label(x,y+dy,f'{v:+.2f}%',9,b,col,'centre')
for i,l in enumerate(L):label(X(i),414,f'{l:,}',9.3,b,ink,'centre')
label(319,436,'Maximum window in positions',9,r,muted,'centre')
body(44,470,518,'Point estimates for natural text. Negative values favour joint correction. The curves show a quality difference at a common cap. They cannot measure a saving at matched quality.',10.2,13)
sub(529,'A proxy can point the wrong way')
body(44,552,519,'At 8,192 positions the cheap proxy indicated a work–error gain of about 4.6%. Full gradients showed penalties of 7.4% and 13.0% on two diagnostic seeds. Remote-key accuracy across the synthetic panels was 6.19% to 6.46%, near 6.25% chance.',11.3,15.5)
sub(631,'An industrial test would need stronger evidence')
body(44,655,517,'First demonstrate use of remote information. Check that a cheap residual score predicts full-gradient gains, then charge its cost against tuned alternatives. Smaller studies cannot determine the outcome for much longer windows or other attention architectures.',11.3,15.5)
label(44,730,'Exploratory direction only. No priority, peer review or production speed-up is claimed.',10,b,green)
link(44,754,'Chart data',GH+'context_scaling/findings/joint_vs.csv')
link(162,754,'Full gradients',GH+'context_scaling/findings/gradient_checks.csv')
link(299,754,'Matched-quality costs',GH+'context_scaling/findings/savings.csv')
finish()
c.save()
