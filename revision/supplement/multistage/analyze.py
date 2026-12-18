"""Compare fitted ATE estimators in two designs, using common samples within setting."""
import csv
from pathlib import Path
import sys
import numpy as np

root=Path(__file__).resolve().parent
base=Path(sys.argv[1]) if len(sys.argv)>1 else root/'results'
fixed=Path(sys.argv[2]) if len(sys.argv)>2 else root/'fixed'/'results'
target=.15
gamma_values=(0.,.25)
methods=('coarsened','sequential','product_ipw')
sizes={'growing':range(1,6),'fixed':range(2,6)}

def load(p):
    return np.genfromtxt(p,delimiter=',',names=True,dtype=float,encoding='utf8')

def save(name,rows):
    with (base/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def same(x,y):
    np.testing.assert_allclose(x,y,rtol=1.e-10,atol=1.e-12)

a=load(base/'growing.csv')
b=load(fixed/'replicates.csv')
old=list(csv.DictReader((fixed/'summary.csv').open()))
assert len(a)==8000 and len(b)==2000
D={}
for g in gamma_values:
    full=b[b['gamma']==g]
    assert np.array_equal(full['replicate'],np.arange(1000))
    for k in sizes['growing']:
        # The third recording step is absent at K=1 and K=2.
        block=a[(a['K']==k)&(a['gamma']==(0. if k<3 else g))]
        assert np.array_equal(block['replicate'],np.arange(1000))
        assert np.all(block['n']==5000) and np.all(full['n']==5000)
        D['growing',g,k]={field:block[field] for field in ('complete','sequential','sequential_se','coarsened','coarsened_se','product_ipw')}
        if k==1:
            same(block['sequential'],block['coarsened'])
        if k>=2:
            D['fixed',g,k]=dict(complete=full['R5'],sequential=full['seq'+str(k)],
                sequential_se=full['seq'+str(k)+'_se'],coarsened=full['coarsened'],
                coarsened_se=full['coarsened_se'],product_ipw=full['product_ipw'])
        if k==5:
            for field in D['fixed',g,k]:
                same(D['growing',g,k][field],D['fixed',g,k][field])
summary=[]; contrasts=[]
for design,ks in sizes.items():
    for g in gamma_values:
        for k in ks:
            data=D[design,g,k]
            sq={}
            for m in methods:
                est=data[m]
                err=est-target
                N=len(est)
                q=err**2
                sq[m]=q
                rmse=np.sqrt(q.mean())
                entry=dict(design=design,K=k,gamma=g,method=m,n=5000,replicates=N,
                    complete=data['complete'].mean(),mean=est.mean(),bias=err.mean(),sd=est.std(ddof=1),
                    bias_mcse=est.std(ddof=1)/np.sqrt(N),rmse=rmse,
                    rmse_mcse=q.std(ddof=1)/(2*rmse*np.sqrt(N)))
                same(rmse**2,err.mean()**2+(N-1)*entry['sd']**2/N)
                if m+'_se' in data:
                    cov=np.mean(abs(err)<=1.96*data[m+'_se'])
                    entry.update(coverage=cov,coverage_mcse=np.sqrt(cov*(1-cov)/N))
                if design=='fixed':
                    oldname='seq'+str(k) if m=='sequential' else m
                    z=next(x for x in old if float(x['gamma'])==g and x['method']==oldname)
                    for name in ('mean','bias','sd','rmse','rmse_mcse','complete','bias_mcse','coverage'):
                        if name in entry:
                            same(entry[name],float(z[name]))
                summary.append(entry)
                print(f"{design:8} {g:4.2f} {k} {m:11}  mean {est.mean():.5f}  bias {err.mean():.5f}   RMSE {rmse:.5f}   complete {100*entry['complete']:.1f}%")
            for other in ('coarsened','product_ipw'):
                u,v=sq['sequential'],sq[other]
                x,y=np.sqrt(u.mean()),np.sqrt(v.mean())
                se=np.std(v/(2*y)-u/(2*x),ddof=1)/np.sqrt(N)
                pse=100*np.std(x*v/(2*y**3)-u/(2*x*y),ddof=1)/np.sqrt(N)
                pct=100*(1-x/y)
                contrasts.append(dict(design=design,K=k,gamma=g,comparator=other,rmse_gap=y-x,
                    gap_mcse=se,gap_lower=y-x-1.96*se,gap_upper=y-x+1.96*se,
                    reduction_pct=pct,reduction_mcse_pct=pse,lower_pct=pct-1.96*pse,upper_pct=pct+1.96*pse))
save('summary.csv',summary)
save('contrasts.csv',contrasts)
print("The five-stage estimates agree replicate by replicate across both designs.")
