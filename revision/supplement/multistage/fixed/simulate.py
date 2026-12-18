"""Compare nested monotone recording schemes on identical simulated samples."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import itertools
from pathlib import Path
import numpy as np
from scipy.special import expit


SEED = 2026121805
TRUTH = .15
N = 5000
GAMMAS = (0., .25)
CHECKS = ((2,5), (1,2,5), (1,2,3,5), (1,2,3,4,5))
METHODS = ['seq2','seq3','seq4','seq5','product_ipw','coarsened']

def logit(X, y, weights=1.):
    b = np.zeros(X.shape[1])
    for _ in range(60):
        p = expit(X @ b)
        change = np.linalg.solve(X.T @ ((weights*p*(1-p))[:, None]*X), X.T @ (weights*(y-p)))
        b += change
        if np.abs(change).max() < 1e-9:
            return b
    raise RuntimeError("Failed logistic fit")

def means(k, v, count=8):
    counts = np.bincount(k, minlength=count)
    if counts.min() == 0:
        raise ValueError('Empty stratum')
    return np.bincount(k, weights=v, minlength=count)/counts

def predict_projection(B, target, training, observed, cells):
    q = np.full(len(cells), np.nan)
    for cell in range(8):
        fit = training & (cells == cell)
        predict = observed & (cells == cell)
        # One common slope penalty stabilizes rare L2 values within a cell.
        X = B[fit]
        if not len(X):
            raise ValueError('Empty training cell')
        penalty = np.eye(X.shape[1])
        penalty[0,0] = 0
        coeff = np.linalg.solve(X.T @ X + penalty, X.T @ target[fit])
        q[predict] = B[predict] @ coeff
    return q

def causal_score(X, a, y, train_s, s, prob):
    """Compute G only for complete cases. All coefficient estimates use training cases."""
    e = np.clip(expit(X[s] @ logit(X[train_s], a[train_s], 1/prob[train_s])), .01, .99)
    mu = []
    for arm in (0, 1):
        ix = train_s & (a == arm)
        v = X[ix]
        b = np.linalg.solve(v.T @ (v/prob[ix,None]), v.T @ (y[ix]/prob[ix]))
        mu.append(X[s] @ b)
    g = np.full(len(s), np.nan)
    g[s] = (mu[1]-mu[0] + a[s]*(y[s]-mu[1])/e - (1-a[s])*(y[s]-mu[0])/(1-e))
    return g

def write_csv(file,rows):
    with open(file,'w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)

def fit_scheme(w, a, y, blocks, fold):
    """Use only retained blocks, each an n by block-size array with absent rows set to NaN."""
    n=len(a)
    K=len(blocks)
    R=[np.ones(n,dtype=bool)]
    X=[np.column_stack((np.ones(n),w))]
    end=[0]
    for b in blocks:
        seen=np.isfinite(b[:,0])
        assert (np.isfinite(b)==seen[:,None]).all() and (seen<=R[-1]).all()
        R.append(seen)
        end.append(end[-1]+b.shape[1])
        X.append(np.column_stack((X[-1],b)))
    assert 2 in end and end[-1]==5
    S=R[-1]
    k=(2*(w+1)+2*a+y).astype(int)
    # Available when a block beyond L2 is about to be recorded.
    after2=R[end.index(2)]
    h=np.full(n,-1,dtype=int)
    h[after2]=((2*a[after2]-1)*X[end.index(2)][after2,3]>0).astype(int)
    basis={}
    for j in range(1,K):
        x=X[j][:,2]
        d=X[j][:,3:]
        basis[j]=np.column_stack((np.ones(n),x,x*x,d,x[:,None]*d))
    H=np.full(n,np.nan)
    ipw=np.zeros(n)
    cc=np.full(n,np.nan)
    weights=np.zeros(n)
    for f in range(5):
        val=fold==f
        tr=~val
        s=tr&S
        vs=val&S
        pi=[None]
        cum=[np.ones(n)]
        for j in range(1,K+1):
            prev=R[j-1]
            risk=tr&prev
            group,ng=(k,8) if end[j]<=2 else (h,2)
            assert (group[prev]>=0).all()
            pj=np.full(n,np.nan)
            pj[prev]=means(group[risk],R[j][risk],ng)[group[prev]]
            assert (pj[prev]>0).all()
            pi.append(pj)
            cum.append(cum[-1]*pj)
        c=cum[-1]
        weights[vs]=1/c[vs]
        G=causal_score(X[-1],a,y,s,S,c)
        ipw[vs]=G[vs]/c[vs]
        # K backward updates. Q[j] predicts the augmented value from stage j+1.
        Q=[None]*K+[G]
        u=G.copy()
        for j in range(K,0,-1):
            train=tr&R[j]
            if j==1:
                q=means(k[train],u[train])[k]
            else:
                q=predict_projection(basis[j-1],u,train,R[j-1],k)
            Q[j-1]=q
            nxt=q.copy()
            idx=R[j]
            nxt[idx]+=(u[idx]-q[idx])/pi[j][idx]
            u=nxt
        H[val]=u[val]
        direct=Q[0].copy()
        for j in range(1,K+1):
            idx=R[j]
            direct[idx]+=(Q[j][idx]-Q[j-1][idx])/cum[j][idx]
        assert np.allclose(H[val],direct[val],rtol=1e-10,atol=1e-10)
        if K==2:
            rho=means(k[tr],S[tr])[k]
            assert (rho>0).all()
            gc=causal_score(X[-1],a,y,s,S,rho)
            qc=means(k[s],gc[s])[k]
            cc[val]=qc[val]
            cc[vs]+=(gc[vs]-qc[vs])/rho[vs]
    assert np.isfinite(H).all()
    return H,ipw,cc,weights

def one(rep):
    n=N
    rng=np.random.default_rng([SEED,n,rep])
    w,l2,l3,l4,l5=2*rng.integers(2,size=(5,n))-1
    x=rng.uniform(-1,1,n)
    L=np.column_stack((x,l2,l3,l4,l5))
    e=expit(-.10+.40*w+.90*x+.45*l2+.35*l3+.35*l4+.25*l5)
    a=(rng.random(n)<e).astype(int)
    mu=.425+.15*a+.04*w+.12*x+.07*l2+.07*l3+.07*l4+.03*l5
    assert np.all((mu>0)&(mu<1))
    y=(rng.random(n)<mu).astype(int)
    p1=expit(1.15+.35*w+.20*a-.65*y)
    p2=expit(.10+.20*w-.30*a+.25*y)
    unif=rng.random((5,n))
    fold=rng.permutation(n)%5
    result=[]
    for gamma in GAMMAS:
        p3=.65+gamma*(2*a-1)*l2
        P=[p1,p2,p3,.80,.80]
        record=[np.ones(n,dtype=bool)]
        for j,p in enumerate(P):
            record.append(record[-1] & (unif[j]<p))
        row=dict(gamma=gamma,replicate=rep,n=n)
        for j in range(1,6):
            row['R'+str(j)]=record[j].mean()
        for scheme in CHECKS:
            blocks=[]
            start=0
            for stop in scheme:
                # Lose all variables in an unfinished block, before any model is fitted.
                blocks.append(np.where(record[stop][:,None],L[:,start:stop],np.nan))
                start=stop
            H,IPW,CC,wt=fit_scheme(w,a,y,blocks,fold)
            name='seq'+str(len(scheme))
            row[name]=H.mean()
            row[name+'_se']=H.std(ddof=1)/np.sqrt(n)
            if len(scheme)==2:
                previous=wt
                raw=IPW
                row['product_ipw']=IPW.mean()
                row['coarsened']=CC.mean()
                row['coarsened_se']=CC.std(ddof=1)/np.sqrt(n)
            else:
                assert np.allclose(previous,wt,rtol=1e-11,atol=1e-11)
                assert np.allclose(raw,IPW,rtol=1e-9,atol=1e-9)
        assert np.isfinite(list(row.values())).all()
        result.append(row)
    return result

def summarize(rows):
    out, contrasts=[],[]
    for g in GAMMAS:
        d={k:np.array([r[k] for r in rows if r['gamma']==g]) for k in rows[0]}
        m=len(d['n'])
        for name in METHODS:
            err=d[name]-TRUTH
            sd=err.std(ddof=1)
            rmse=np.sqrt(np.mean(err**2))
            line=dict(gamma=g,method=name,reps=m,n=N,mean=d[name].mean(),bias=err.mean(),
                      bias_mcse=sd/np.sqrt(m),sd=sd,rmse=rmse,
                      rmse_mcse=(err**2).std(ddof=1)/(2*rmse*np.sqrt(m)),complete=d['R5'].mean())
            if name+'_se' in d:
                cov=(abs(err)<=1.96*d[name+'_se']).mean()
                line.update(coverage=cov,coverage_mcse=np.sqrt(cov*(1-cov)/m))
            out.append(line)
        for left,right in list(zip(METHODS[1:4],METHODS[:3]))+[('seq5','seq2'),('seq5','coarsened'),('seq5','product_ipw')]:
            u=(d[left]-TRUTH)**2
            v=(d[right]-TRUTH)**2
            a=np.sqrt(u.mean())
            b=np.sqrt(v.mean())
            se=(u/(2*a)-v/(2*b)).std(ddof=1)/np.sqrt(m)
            contrasts.append(dict(gamma=g,left=left,right=right,difference=a-b,paired_mcse=se,
                                  lower=a-b-1.96*se,upper=a-b+1.96*se))
    return out,contrasts

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--reps',type=int,default=1000)
    p.add_argument('--out',type=Path,default=Path('reproduced'))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i,pair in enumerate(pool.map(one,range(args.reps),chunksize=3),start=1):
            rows.extend(pair)
            if i%100==0: print(i,'paired replicates completed',flush=True)
    summary,paired=summarize(rows)
    write_csv(args.out/'replicates.csv',rows)
    write_csv(args.out/'summary.csv',summary)
    write_csv(args.out/'paired.csv',paired)
