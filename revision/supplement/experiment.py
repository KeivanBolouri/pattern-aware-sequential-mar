"""Monte Carlo study with a continuous first confounder. No external data.
Run: python experiment.py --jobs 4 --out results
"""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from scipy.special import expit
from pathlib import Path
import argparse, csv, itertools, math, functools
from concurrent.futures import ProcessPoolExecutor

SEED=20261218
TARGET=.15
N_IMP=20
SIZES=(2500,5000)
GAMMAS=(0.,1.5)

def encode(w,a,y):
    return (2*(w+1)+2*a+y).astype(int)

def truth(w,x,d,a):
    return expit(-.1+.4*w+.9*x+.45*d), .425+.15*a+.08*w+.16*x+.09*d

def response(w,a,y,x,gamma):
    return (expit(1.15+.35*w+.2*a-.65*y),
            expit(.1+.2*w-.3*a+.25*y+gamma*(2*a-1)*x))

def pseudo(w,a,y,x,d,mode="true"):
    """Working causal pseudo-outcomes. Mode 'e' keeps e, 'mu' keeps both means."""
    e,mu=truth(w,x,d,a)
    if mode in ('mu','neither'):
        e=.5
    if mode in ('e','neither'):
        mu=.425+.15*a+.08*w+.09*d
    return TARGET+(a/e-(1-a)/(1-e))*(y-mu)

def conditional(w,a,y,x,mode='true'):
    """Sum out D=L2 conditional on observed Z1, using Bayes' rule."""
    den=num=0.
    for d in (-1,1):
        e,mu=truth(w,x,d,a)
        mass=.5*np.where(a==1,e,1-e)*np.where(y==1,mu,1-mu)
        den=den+mass
        num=num+mass*pseudo(w,a,y,x,d,mode)
    return den,num/den

@functools.lru_cache(None)
def integrate(gamma,order=96):
    """Gaussian quadrature over L1 and exact summation over discrete variables."""
    x,weights=np.polynomial.legendre.leggauss(order)
    res={k:np.zeros(8) for k in ('pr','pi1','m','true','e','mu','neither','var1','resid','sel','selvar')}
    for w,a,y in itertools.product((-1,1),(0,1),(0,1)):
        j=int(2*(w+1)+2*a+y)
        den,q1=conditional(w,a,y,x)
        p=den*weights/4 # W mass=.5 and x density=.5
        res['pr'][j]=p.sum()
        p=p/p.sum()
        pi1,pi2=response(w,a,y,x,gamma)
        res['pi1'][j]=pi1
        m=res['m'][j]=p@pi2
        for key in ('true','e','mu','neither'):
            res[key][j]=p@conditional(w,a,y,x,key)[1]
        delta=q1-res['true'][j]
        res['var1'][j]=p@(delta**2)
        res['sel'][j]=p@(pi2*delta)/m
        res['selvar'][j]=p@((1/pi2-1)*delta**2/pi1)
        for d in (-1,1):
            e,mu=truth(w,x,d,a)
            pd=.5*(e if a else 1-e)*(mu if y else 1-mu)/den
            res['resid'][j]+=p@(pd*(pseudo(w,a,y,x,d)-q1)**2/(pi1*pi2))
    pr=res['pr']
    assert abs(pr.sum()-1)<1e-12
    for key in ('true','e','mu'):
        assert abs(pr@res[key]-TARGET)<1e-12
    return res

def population(gamma,order=96):
    t=integrate(gamma,order)
    pr,p1,m=t['pr'],t['pi1'],t['m']
    pbar=pr@p1
    ans=dict(gamma=gamma,ate=pr@t['true'],complete=pr@(p1*m),partial=pr@(p1*(1-m)),
             neither=pr@(1-p1),bias_marginal=pr@t['sel'],
             bias_both_causal_wrong=pr@t['neither']-TARGET,
             bias_both_stage1_wrong=pr@((1-p1/pbar)*(TARGET-t['true'])),
             bias_both_stage2_wrong=pr@t['sel'])
    v0=pr@((t['true']-TARGET)**2)
    seq=v0+pr@(t['var1']/p1+t['resid'])
    ans['variance_seq']=seq
    if gamma==0:
        cc=v0+pr@(t['var1']/(p1*m)+t['resid'])
        gap=pr@t['selvar']
        assert abs(cc-seq-gap)<1e-12 and abs(ans['bias_marginal'])<1e-12
        ans.update(variance_cc=cc,eq19=gap,percent_gain=100*gap/cc)
    return ans

def fixed_scores(w,a,y,k,r,s,x,d,gamma):
    """All inputs except w,a,y and k are masked at unavailable observations."""
    t=integrate(gamma)
    p1=t['pi1'][k]
    p2=response(w[r],a[r],y[r],x[r],gamma)[1]
    m=t['m'][k]
    sr=s[r]
    out={}
    for mode in ('true','e','mu','neither'):
        q0=t[mode][k]
        q1=conditional(w[r],a[r],y[r],x[r],mode)[1]
        g=pseudo(w[s],a[s],y[s],x[s],d[s],mode)
        def score(b0,b1,h1,h2):
            return b0.mean()+(((b1-b0[r])/h1[r]).sum()+
                  ((g-b1[sr])/(h1[s]*h2[sr])).sum())/len(k)
        if mode=='true':
            out['oracle_seq']=score(q0,q1,p1,p2)
            out['IPW_history']=(g/(p1[s]*p2[sr])).sum()/len(k)
            out['IPW_marginal']=(g/(p1[s]*m[s])).sum()/len(k)
            out['aug_marginal']=q0.mean()+((g-q0[s])/(p1[s]*m[s])).sum()/len(k)
            out['fail_stage1']=score(np.full_like(q0,TARGET),q1,np.full_like(p1,t['pr']@t['pi1']),p2)
            out['fail_stage2']=score(q0,q0[r],p1,m[r])
            assert abs(out['fail_stage2']-out['aug_marginal'])<1e-12
            if gamma==0:
                assert abs(out['IPW_history']-out['IPW_marginal'])<1e-12
        if mode=='neither':
            out['fail_causal']=score(q0,q1,p1,p2)
        if gamma>0 and mode in ('e','mu'):
            for stage1,stage2 in itertools.product(('p1','q0'),('p2','q1')):
                # Retain exactly the indicated side of each pair.
                b0,h1=(np.full_like(q0,TARGET),p1) if stage1=='p1' else (q0,np.full_like(p1,t['pr']@t['pi1']))
                b1,h2=(q0[r],p2) if stage2=='p2' else (q1,m[r])
                out['_'.join(('fixed',mode,stage1,stage2))]=score(b0,b1,h1,h2)
    return out

def logit(X,y,wt=1.):
    b=np.zeros(X.shape[1])
    for _ in range(60):
        p=expit(X@b)
        inc=np.linalg.solve(X.T@((wt*p*(1-p))[:,None]*X),X.T@(wt*(y-p)))
        b+=inc
        if np.max(np.abs(inc))<1e-9:
            return b
    raise RuntimeError("Logit failed to converge")

def linear(X,y,wt):
    return np.linalg.solve(X.T@(wt[:,None]*X),X.T@(wt*y))

def means(k,v):
    n=np.bincount(k,minlength=8)
    if n.min()==0:
        raise ValueError('Empty stratum')
    return np.bincount(k,weights=v,minlength=8)/n

def fitted(w,a,y,k,r,s,x,d,fold):
    """Five-fold estimation. Every access to X and D used in fitting is restricted
    to first-stage and complete observations respectively. Prediction uses the
    same masking. Quadratic Q1 is an approximation, not an oracle regression."""
    n=len(w)
    out={key:np.zeros(n) for key in ('sequential','coarsened','estimated_IPW_G',
                                      'omit_e','omit_mu','omit_both','flat_projections')}
    z0=np.column_stack((np.ones(n),w,a,y))
    z1=np.column_stack((z0,(2*a-1)*x))
    v=np.column_stack((np.ones(n),w,x,d))
    reduced=v[:,[0,1,3]]
    for f in range(5):
        val=fold==f
        tr=~val
        rr=r&tr
        ss=s&tr
        p1=np.clip(expit(z0@logit(z0[tr],r[tr])),.01,1.)
        p2=np.full(n,np.nan)
        p2[r]=np.clip(expit(z1[r]@logit(z1[rr],s[rr])),.01,1.)
        rho=np.clip(means(k[tr],s[tr])[k],.01,1.)
        def causal(X,p):
            wt=1/p[ss]
            e=np.clip(expit(X[s]@logit(X[ss],a[ss],wt)),.01,.99)
            mu=[]
            for b in (0,1):
                ix=ss&(a==b)
                mu.append(X[s]@linear(X[ix],y[ix],1/p[ix]))
            return e,mu
        def gscore(pair1,pair2):
            e=pair1[0]
            g=np.full(n,np.nan)
            m0,m1=pair2[1]
            g[s]=m1-m0+a[s]*(y[s]-m1)/e-(1-a[s])*(y[s]-m0)/(1-e)
            return g
        co=causal(v,rho)
        g=gscore(co,co)
        b0=means(k[ss],g[ss])[k]
        sv=val&s
        rv=val&r
        out['coarsened'][val]=b0[val]
        out['coarsened'][sv]+=(g[sv]-b0[sv])/rho[sv]
        h=causal(v,p1*p2)
        low=causal(reduced,p1*p2)
        names=('sequential','omit_e','omit_mu','omit_both')
        G=np.column_stack([gscore(l,t) for l,t in [(h,h),(low,h),(h,low),(low,low)]])
        out['estimated_IPW_G'][sv]=G[sv,0]/(p1[sv]*p2[sv])
        out['flat_projections'][val]=G[ss,0].mean()
        out['flat_projections'][sv]+=(G[sv,0]-G[ss,0].mean())/(p1[sv]*p2[sv])
        B=np.column_stack((np.ones(n),x,x*x))
        q1=np.full_like(G,np.nan)
        for j in range(8):
            fit=ss&(k==j)
            allj=r&(k==j)
            coefs=np.linalg.lstsq(B[fit],G[fit],rcond=None)[0]
            q1[allj]=B[allj]@coefs
        h2=q1.copy()
        h2[s]+=(G[s]-q1[s])/p2[s,None]
        for j,key in enumerate(names):
            q0=means(k[rr],h2[rr,j])[k]
            out[key][val]=q0[val]
            out[key][rv]+=(h2[rv,j]-q0[rv])/p1[rv]
    if any(not np.isfinite(t).all() for t in out.values()):
        raise ValueError('Nonfinite score')
    ans={k:b.mean() for k,b in out.items()}
    for name in ('sequential','coarsened'):
        ans[name+'_se']=out[name].std(ddof=1)/np.sqrt(n)
    return ans

def impute(w,a,y,k,r,s,x,d,rng):
    """Sequential donor imputation. Pool point estimates only, no Rubin intervals."""
    n=len(w)
    X=np.broadcast_to(x,(N_IMP,n)).copy()
    D=np.broadcast_to(d,(N_IMP,n)).copy()
    for j in range(8):
        region=k==j
        ix=region&~r
        X[:,ix]=rng.choice(x[region&r],size=(N_IMP,ix.sum()))
        donors=np.flatnonzero(region&s)
        donors=donors[np.argsort(x[donors])]
        if len(donors)<5:
            raise ValueError('Too few donors')
        # Five nearest neighbours in sorted 1-D data. Boundaries between
        # consecutive 5-neighbour windows are their outside points' midpoints.
        grid=x[donors]
        cuts=(grid[:-5]+grid[5:])/2
        need=region&~s
        start=np.searchsorted(cuts,X[:,need])
        D[:,need]=d[donors[start+rng.integers(5,size=start.shape)]]
    if not (np.isfinite(X).all() and np.isfinite(D).all()):
        raise ValueError('Missing imputation')
    # Standardize two arm-specific least-squares fits over each completed sample.
    V=np.stack([np.ones_like(X),np.broadcast_to(w,X.shape),X,D],axis=2)
    avg=V.mean(axis=1)
    result=np.zeros(N_IMP)
    for b in (0,1):
        T=V[:,a==b,:]
        beta=np.linalg.solve(T.transpose(0,2,1)@T,(T.transpose(0,2,1)@y[a==b])[...,None])
        result+=(2*b-1)*(avg*beta[:,:,0]).sum(axis=1)
    return result.mean()

def one(job):
    n,rep=job
    rng=np.random.default_rng([SEED,n,rep,0])
    w=2*rng.integers(2,size=n)-1
    x=rng.uniform(-1,1,n)
    d=2*rng.integers(2,size=n)-1
    a=(rng.random(n)<truth(w,x,d,0)[0]).astype(int)
    y=(rng.random(n)<truth(w,x,d,a)[1]).astype(int)
    k=encode(w,a,y)
    u,v=rng.random((2,n))
    fold=rng.permutation(n)%5
    rows=[]
    for index,gamma in enumerate(GAMMAS):
        p1,p2=response(w,a,y,x,gamma)
        r=u<p1
        s=r&(v<p2)
        data=(w,a,y,k,r,s,np.where(r,x,np.nan),np.where(s,d,np.nan))
        row=dict(n=n,replicate=rep,gamma=gamma,complete=s.mean(),partial=(r&~s).mean(),
                 neither=(~r).mean())
        row.update(fixed_scores(*data,gamma))
        row.update(fitted(*data,fold))
        row['imputation']=impute(*data,np.random.default_rng([SEED,n,rep,index+1]))
        rows.append(row)
    return rows

def write_csv(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with open(path,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

def summarize(rows):
    summary=[]
    contrasts=[]
    for n,gamma in itertools.product(SIZES,GAMMAS):
        subset=[z for z in rows if z['n']==n and z['gamma']==gamma]
        estimates={k:np.array([z[k] for z in subset]) for k in subset[0]}
        N=len(subset)
        for name,est in estimates.items():
            if name in ('n','replicate','gamma','complete','partial','neither') or name.endswith('_se'):
                continue
            err=est-TARGET
            sd=est.std(ddof=1)
            out=dict(n=n,gamma=gamma,method=name,B=N,mean=est.mean(),bias=err.mean(),
                    sd=sd,rmse=np.sqrt(np.mean(err**2)),bias_mcse=sd/math.sqrt(N))
            if name+'_se' in estimates:
                se=estimates[name+'_se']
                cov=(abs(err)<=1.96*se).mean()
                out.update(mean_se=se.mean(),coverage=cov,coverage_mcse=np.sqrt(cov*(1-cov)/N))
            summary.append(out)
        for left,right in [('imputation','sequential'),('IPW_marginal','IPW_history'),
                           ('coarsened','sequential'),('omit_both','sequential')]:
            x=estimates[left]-TARGET
            y=estimates[right]-TARGET
            mse=x*x-y*y
            a,b=np.sqrt(np.mean(x*x)),np.sqrt(np.mean(y*y))
            diff=x*x/(2*a)-y*y/(2*b)
            contrasts.append(dict(n=n,gamma=gamma,left=left,right=right,B=N,
                diff_bias=(x-y).mean(),diff_bias_mcse=(x-y).std(ddof=1)/np.sqrt(N),
                diff_mse=mse.mean(),diff_mse_mcse=mse.std(ddof=1)/np.sqrt(N),
                diff_rmse=a-b,diff_rmse_mcse=diff.std(ddof=1)/np.sqrt(N)))
    return summary,contrasts

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--jobs',type=int,default=1)
    parser.add_argument('--reps',type=int,default=1000)
    args=parser.parse_args()
    assert args.reps>1
    args.out.mkdir(parents=True,exist_ok=True)
    pop=[population(g) for g in GAMMAS]
    for result in pop:
        alt=population(result['gamma'],192)
        assert max(abs(alt[k]-v) for k,v in result.items())<1e-10
        print(result,flush=True)
    write_csv(args.out/'population.csv',pop)
    jobs=itertools.product(SIZES,range(args.reps))
    rows=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i,both in enumerate(pool.map(one,jobs,chunksize=4)):
            rows.extend(both)
            if i%100==99:
                print(i+1,'paired replicates completed',flush=True)
    write_csv(args.out/'replicates.csv',rows)
    summary,contrasts=summarize(rows)
    write_csv(args.out/'summary.csv',summary)
    write_csv(args.out/'paired.csv',contrasts)

if __name__=='__main__':
    run()
