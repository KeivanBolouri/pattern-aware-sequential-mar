"""Vector figures from the paired multistage MAR simulations. Run with Python 3.11+."""
from pathlib import Path
import csv
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT=Path(__file__).resolve().parent
out=ROOT/'build'
out.mkdir(exist_ok=True)
for name,f in [('roman','inter/Inter_400Regular.ttf'),('bold','inter/Inter_700Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(ROOT/'fonts'/f)))

def read(name):
    with (ROOT/'data'/name).open(encoding='utf8') as fp: return list(csv.DictReader(fp))
rows={(r['design'],int(r['K']),float(r['gamma']),r['method']):r for r in read('summary.csv')}
def v(k,g,m,metric='rmse',design='growing'):
    return float(rows[design,k,g,m][metric])

s,co,ip='sequential','coarsened','product_ipw'
names={s:'Sequential',co:'Coarsened',ip:'Complete-case IPW'}
colors={s:'#00786D',co:'#BD4B16',ip:'#375BB0'}
light={s:'#BCE6DE',co:'#F9D6BF',ip:'#D3DFF7'}
ink='#152D42'
mid='#435B70'
muted='#53677A'
rule='#D3DDE2'
grid='#DCE4EA'
white='#FFFFFF'
W,H=1240,734
a,b=0.,.25
true=.15
def start(fn,title,scale=1.):
    global c
    c=canvas.Canvas(str(out/(fn+'.pdf')),pagesize=(W*scale,H*scale),pageCompression=1,invariant=1)
    c.scale(scale,scale)
    c.setTitle(title)
    c.setAuthor('')
    c.setCreator('Python and ReportLab')
    c.setLineJoin(1)
    c.setLineCap(1)
def done():
    c.showPage()
    c.save()
def text(x,y,t,sz=19,col=ink,f='roman',anchor='left',maxw=None):
    length=pdfmetrics.stringWidth(t,f,sz)
    if maxw and length>maxw: print('Text width',round(length,1),'exceeds', maxw, t)
    xp=x-(length if anchor=='right' else length/2 if anchor=='center' else 0)
    assert xp>=0 and xp+length<W+1, (t,xp,length)
    c.setFillColor(HexColor(col))
    c.setFont(f,sz)
    c.drawString(xp,H-y,t)
def line(x1,y1,x2,y2,color=rule,lw=1,dash=()):
    c.setLineWidth(lw); c.setStrokeColor(HexColor(color)); c.setDash(dash)
    c.line(x1,H-y1,x2,H-y2); c.setDash()
def path(points,color,lw=1,fill=None,closed=False,dash=()):
    p=c.beginPath(); p.moveTo(points[0][0],H-points[0][1])
    for x,y in points[1:]: p.lineTo(x,H-y)
    if closed: p.close()
    if color: c.setStrokeColor(HexColor(color))
    if fill: c.setFillColor(HexColor(fill))
    c.setLineWidth(lw); c.setDash(dash); c.drawPath(p,stroke=int(bool(color)),fill=int(bool(fill)));c.setDash()
def circle(x,y,r,border,face,stroke=1.5):
    c.setStrokeColor(HexColor(border));c.setFillColor(HexColor(face));c.setLineWidth(stroke)
    c.circle(x,H-y,r,stroke=1,fill=1)
def mark(m,x,y,r=6):
    if m==s: circle(x,y,r,white,colors[m],1.7)
    if m==co: path([(x-r,y-r),(x+r,y-r),(x+r,y+r),(x-r,y+r)],colors[m],2.9,white,True)
    if m==ip: path([(x,y-1.15*r),(x+1.12*r,y+.90*r),(x-1.12*r,y+.90*r)],colors[m],2.7,white,True)
def publication():
    """Single figure laid out for a 6.4-inch-wide text column."""
    global W,H
    W,H=1200,955
    start('CJS_Stage_Figure','Treatment effect estimation under two recording mechanisms',460.8/1200)
    data=np.genfromtxt(ROOT/'data/growing.csv',delimiter=',',names=True)
    for i,(m,x,style) in enumerate([(s,120,()),(co,440,(13,8)),(ip,759,(3,8))]):
        path([(x,32),(x+67,32)],colors[m],4.3,dash=style)
        mark(m,x+33.5,32,8)
        text(x+81,40,names[m],24,ink,'bold')
    line(17,68,1183,68,rule,1.5)
    for j,g in enumerate((a,b)):
        L=10+600*j
        X=lambda k:L+116+88*(k-1)
        Y=lambda p:507-337*(p-.01)/.05
        text(L+295,111,('A   Fixed probability of recording L₃' if j==0 else 'B   History-dependent recording of L₃'),26,ink,'bold','center')
        text(L+295,143,('65% after observing L₂' if j==0 else '40% or 90%, depending on treatment and L₂'),21,mid,'roman','center')
        for i in range(1,7):
            y=Y(i*.01)
            line(X(1)-11,y,X(5)+6,y,grid if i>1 else '#92A8B7',1.5)
            text(X(1)-23,y+7,f'{i/100:.2f}',21,mid,'roman','right')
        c.saveState()
        c.translate(L+20,H-338.5); c.rotate(90)
        c.setFont('bold',23); c.setFillColor(HexColor(ink)); c.drawCentredString(0,0,'RMSE (lower is better)')
        c.restoreState()
        line(X(3),170,X(3),507,'#9AABB8',1.5,(4,5))
        for m,dash in [(ip,(3,8)),(co,(13,8)),(s,())]:
            pts=[(X(k),Y(v(k,g,m))) for k in range(1,6)]
            path(pts,colors[m],4.5,dash=dash)
            offset=({s:10,co:-10,ip:0}[m] if g==0 else 0)
            yy=pts[-1][1]
            text(X(5)+20,yy+offset+7,f'{v(5,g,m):.5f}',20.5,colors[m],'bold')
        for k in range(1,6):
            text(X(k),540,str(k),22,ink,'roman','center')
            for m in (ip,co,s):
                mark(m,X(k),Y(v(k,g,m)),{ip:10.4,co:7.4,s:5.3}[m] if k<3 else 8.5)
        text(X(3),579,'Number of stages',23,ink,'bold','center')
    line(17,604,1183,604,rule,1.5)
    text(600,649,'Treatment effect estimates at five stages',26,ink,'bold','center')
    text(600,684,'Symbols show means. Each segment spans the 5th to 95th percentiles of 1,000 estimates.',21.5,mid,'roman','center')
    quantile_rows=[]
    for j,g in enumerate((a,b)):
        L=10+j*600
        X=lambda val:L+83+(val-.03)*1950
        for i in range(1,6):
            t=i*.05
            if i==3: line(X(t),710,X(t),877,ink,2.25,(5,5))
            else: line(X(t),710,X(t),877,grid,1.5)
            text(X(t),902,f'{t:.2f}',21,ink if i==3 else mid,'bold' if i==3 else 'roman','center')
        for idx,m in enumerate((s,co,ip)):
            samples=data[m][(data['K']==5)&(data['gamma']==g)]
            lo,hi=np.quantile(samples,[.05,.95])
            mu=samples.mean()
            quantile_rows.append([g,m,mu,lo,hi])
            yc=734+57*idx
            line(X(lo),yc,X(hi),yc,colors[m],4)
            for val in (lo,hi): line(X(val),yc-9,X(val),yc+9,colors[m],2.8)
            mark(m,X(mu),yc,9)
        text(X(true),938,'True effect',21,ink,'bold','center')
    done()
    with (out/'empirical_ranges.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['gamma','method','mean','p05','p95'])
        writer.writerows(quantile_rows)
    W,H=1240,734

if __name__=='__main__':
    publication()
