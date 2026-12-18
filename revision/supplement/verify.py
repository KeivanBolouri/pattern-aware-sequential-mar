"""Verify the saved replicates, table values, numerical integrals, and example."""
from pathlib import Path
import csv, math, sys, re
from fractions import Fraction as F

root=Path(__file__).resolve().parent
folder=Path(sys.argv[1]) if len(sys.argv)>1 else root/'results'
source=(root.parent/'appendix_e.tex').read_text(encoding='utf-8')

def read(name):
    with open(folder/name,newline='') as f:
        return list(csv.DictReader(f))

def check(a,b,tol=1e-10):
    if abs(float(a)-float(b))>tol or not math.isfinite(float(a)):
        raise AssertionError((a,b))

def table(letter):
    body=source.split('% TABLE-'+letter)[1].split('% END-'+letter)[0]
    return [[float(x) for x in re.findall(r'-?\d+\.\d+',line)] for line in body.splitlines() if '&' in line]

def same(row,expected):
    if len(row)!=len(expected):
        raise AssertionError((row,expected))
    for a,b in zip(row,expected):
        check(a,b,1e-9)

rows=read('replicates.csv')
assert len(rows)==4000
by_group={}
for row in rows:
    key=int(row['n']),float(row['gamma'])
    by_group.setdefault(key,[]).append(row)
    check(float(row['complete'])+float(row['partial'])+float(row['neither']),1)
    check(row['aug_marginal'],row['fail_stage2'])
    if key[1]==0:
        check(row['IPW_marginal'],row['IPW_history'])
assert set(by_group)=={(n,g) for n in (2500,5000) for g in (0,1.5)}
for group in by_group.values():
    assert sorted(int(r['replicate']) for r in group)==list(range(1000))
summary={}
for r in read('summary.csv'):
    n,g,name=int(r['n']),float(r['gamma']),r['method']
    summary[n,g,name]=r
    group=by_group[n,g]
    values=[float(x[name]) for x in group]
    mean=math.fsum(values)/len(values)
    variance=math.fsum((x-mean)**2 for x in values)/(len(values)-1)
    check(r['mean'],mean)
    check(r['bias'],mean-.15)
    check(r['sd'],math.sqrt(variance))
    check(r['bias_mcse'],math.sqrt(variance/len(values)))
    check(r['rmse'],math.sqrt(math.fsum((x-.15)**2 for x in values)/len(values)))
    if r['coverage']:
        cover=sum(abs(x-.15)<=1.96*float(z[name+'_se']) for x,z in zip(values,group))/len(values)
        check(r['coverage'],cover)
    if name.startswith('fixed_'):
        assert abs(float(r['bias'])) < float(r['bias_mcse'])
A,B,C=table('A'),table('B'),table('C')
assert (len(A),len(B),len(C))==(12,4,2)
for i,n in enumerate((2500,5000)):
    for j,key in enumerate(['IPW_history','IPW_marginal','estimated_IPW_G','coarsened','sequential','imputation']):
        exp=[]
        for g in (0,1.5):
            z=summary[n,g,key]
            exp.extend(round(float(z[k]),5) for k in ['bias','rmse'])
            if z['coverage']:
                exp.append(round(100*float(z['coverage']),1))
        same(A[i*6+j],exp)
for j,key in enumerate(('sequential','omit_e','omit_mu','omit_both')):
    same(B[j],[round(float(summary[n,1.5,key][k]),5) for n in (2500,5000) for k in ('bias','bias_mcse','rmse')])
for j,key in enumerate(('e','mu')):
    same(C[j],[round(float(summary[5000,1.5,'fixed_'+key+'_'+pair]['bias']),5)
               for pair in ('p1_p2','p1_q1','q0_p2','q0_q1')])
for r in read('paired.csv'):
    n=int(r['n'])
    g=float(r['gamma'])
    check(r['diff_rmse'],float(summary[n,g,r['left']]['rmse'])-float(summary[n,g,r['right']]['rmse']))
    if r['left']=='imputation':
        assert float(r['diff_rmse'])<0
        if n==5000 and g==1.5:
            check(round(float(r['diff_rmse']),5),-.00157)
            check(round(float(r['diff_rmse_mcse']),5),.00021)
for z in read('population.csv'):
    check(z['ate'],.15)
    if float(z['gamma'])==0:
        check(float(z['variance_cc'])-float(z['variance_seq']),z['eq19'])
        check(round(float(z['percent_gain']),2),8.62)
    else:
        check(round(float(z['bias_marginal']),5),-.05070)
# Exact arithmetic for the two laws in Section 5. Within each A,Y cell the
# probability of being complete with either particular L1 value equals 3/25.
for p,answer in [([F(1,2)]*4,F(0)),([F(1,5),F(1,2),F(1,2),F(4,5)],F(-9,91))]:
    effect=F(0)
    for cell in (p,[1-x for x in p]):
        for prob in cell:
            pi2=F(3,20)/prob
            assert 0<pi2<1 and prob*F(4,5)*pi2==F(3,25)
        c00,c01,c10,c11=cell
        effect+=sum(cell)/4*(c11/(c10+c11)-c01/(c00+c01))
    assert effect==answer
print('Verified 4,000 rows, numerical summaries, Appendix E tables A-C, and the identification example.')
