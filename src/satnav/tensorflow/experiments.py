"""Shared TensorFlow orbit-learning experiments. No data duplication."""
import time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sgp4.api import Satrec, jday

def scale_fit(x):
    m=x.mean(axis=0); s=x.std(axis=0)
    return m,np.where(s<1e-12,1.,s)

def elm(x,y,z,hidden=64,ridge=1e-4,solver='svd',seed=42):
    if ridge<=0: raise ValueError('Use positive ridge for full rank QR')
    x,y,z=[tf.convert_to_tensor(a,tf.float64) for a in (x,y,z)]
    rng=tf.random.Generator.from_seed(seed)
    w=rng.normal((x.shape[1],hidden),dtype=tf.float64)/np.sqrt(x.shape[1])
    b=rng.uniform((hidden,),-1,1,dtype=tf.float64)
    def H(a):
        return tf.concat([tf.tanh(a@w+b),tf.ones((a.shape[0],1),tf.float64)],1)
    h=H(x)
    a=tf.concat([h,tf.sqrt(tf.constant(ridge,tf.float64))*tf.linalg.diag(tf.concat([tf.ones(hidden,tf.float64),tf.zeros(1,tf.float64)],0))],0)
    rhs=tf.concat([y,tf.zeros((hidden+1,y.shape[1]),tf.float64)],0)
    if solver=='qr':
        q,r=tf.linalg.qr(a)
        beta=tf.linalg.triangular_solve(r,tf.transpose(q)@rhs,lower=False)
    elif solver=='svd':
        s,u,v=tf.linalg.svd(a,full_matrices=False)
        tol=tf.reduce_max(s)*max(a.shape)*np.finfo(float).eps
        beta=v@(tf.math.divide_no_nan(tf.transpose(u)@rhs,tf.where(s>tol,s,0.)[:,None]))
    else: raise ValueError(solver)
    return (H(z)@beta).numpy()

def lstm(x,y,z,units=32,epochs=40,seed=42):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model=tf.keras.Sequential([tf.keras.Input(shape=x.shape[1:]),
        tf.keras.layers.LSTM(units),tf.keras.layers.Dense(y.shape[1])])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),loss='mse')
    model.fit(x,y,epochs=epochs,batch_size=32,shuffle=False,verbose=0)
    return model.predict(z,verbose=0),model.count_params()

def rk4(x,dt):
    def f(s):
        r=s[:3]; return np.r_[s[3:],-398600.4418*r/np.linalg.norm(r)**3]
    n=max(1,int(np.ceil(dt/30))); h=dt/n
    for _ in range(n):
        a=f(x); b=f(x+h*a/2); c=f(x+h*b/2); d=f(x+h*c)
        x=x+h*(a+2*b+2*c+d)/6
    return x

def state(s,t):
    jd,fr=jday(t.year,t.month,t.day,t.hour,t.minute,t.second+t.microsecond/1e6)
    e,r,v=s.sgp4(jd,fr)
    if e: raise ValueError(f'SGP4 error {e}')
    return np.r_[r,v]

def iss_cases(root,sequence=8):
    d=pd.read_csv(root/'data/iss/processed/nasa_iss_states.csv')
    t=pd.to_datetime(d.epoch_utc,utc=True,format='mixed')
    if not t.is_monotonic_increasing or t.duplicated().any(): raise ValueError('OEM epochs must be unique and sorted')
    x=d[['x_m','y_m','z_m','vx_mps','vy_mps','vz_mps']].to_numpy()/1000
    rows=[]
    for i in range(sequence-1,len(x)-1):
        dt=(t[i+1]-t[i]).total_seconds()
        if dt!=240 or any((t[j]-t[j-1]).total_seconds()!=240 for j in range(i-sequence+2,i+1)): continue
        rows.append(dict(origin=t[i],target=t[i+1],available=t[i+1],source=str(i),
            seq=x[i-sequence+1:i+1],truth=x[i+1],base=rk4(x[i],dt)))
    return rows

def tle_cases(root,family,norad,horizon,sequence=8):
    d=pd.read_csv(root/f'data/{family}/processed/{norad}/tle_catalog.csv',dtype={'gp_id':str})
    d['epoch']=pd.to_datetime(d.epoch_utc,utc=True,format='mixed')
    d['created']=pd.to_datetime(d.creation_utc,utc=True,format='mixed')
    d['sat']=[Satrec.twoline2rv(a,b) for a,b in zip(d.tle_line1,d.tle_line2)]
    lookup={(r.gp_id,r.epoch):r for r in d.itertuples()}
    c=pd.read_csv(root/f'results/{family}/{norad}/phase1_corrected/sgp4_per_forecast.csv',dtype={'source_gp_id':str,'reference_gp_id':str})
    rows=[]
    for r in c[c.horizon_hours==horizon].itertuples():
        origin=pd.Timestamp(r.origin_utc); target=pd.Timestamp(r.target_utc)
        s=lookup[(r.source_gp_id,pd.Timestamp(r.source_epoch_utc))]
        ref=lookup[(r.reference_gp_id,pd.Timestamp(r.reference_epoch_utc))]
        if s.created>origin or s.epoch>origin or ref.created<target: raise ValueError('Availability violation')
        hist=d[(d.created<=origin)&(d.epoch<=origin)].sort_values(['epoch','created']).drop_duplicates('epoch',keep='last').tail(sequence)
        if len(hist)<sequence: continue
        # Irregular TLE history: include epoch age and publication lag in hours.
        seq=np.array([np.r_[state(q.sat,q.epoch),(origin-q.epoch).total_seconds()/3600,
                    (q.created-q.epoch).total_seconds()/3600] for q in hist.itertuples()])
        rows.append(dict(origin=origin,target=target,available=ref.created,source=r.source_gp_id,
            seq=seq,truth=state(ref.sat,target),base=state(s.sat,target)))
    return rows

def evaluate(rows,model,mode,hidden=64,solver='svd',ridge=1e-4,epochs=40):
    origins=sorted({r['origin'] for r in rows})
    if len(origins)<20: raise ValueError('Insufficient origins')
    cut=origins[int(.7*len(origins))]
    tr=[r for r in rows if r['origin']<cut and r['available']<=cut]
    va=[r for r in rows if r['origin']>=cut]
    if len(tr)<8 or len(va)<3: raise ValueError('Insufficient split samples')
    x,z=[np.stack([r['seq'] for r in group]) for group in (tr,va)]
    if model=='elm': x,z=x.reshape(len(x),-1),z.reshape(len(z),-1)
    m,s=scale_fit(x); x,z=(x-m)/s,(z-m)/s
    y,truth=[np.stack([r['truth'] for r in group]) for group in (tr,va)]
    b,bv=[np.stack([r['base'] for r in group]) for group in (tr,va)]
    if mode=='residual': y=y-b
    ym,ys=scale_fit(y); y=(y-ym)/ys
    start=time.perf_counter()
    if model=='elm':
        p=elm(x,y,z,hidden,ridge,solver); params=(x.shape[1]+1)*hidden+(hidden+1)*y.shape[1]
    else: p,params=lstm(x,y,z,hidden,epochs)
    elapsed=time.perf_counter()-start
    p=p*ys+ym
    if mode=='residual': p=p+bv
    def metrics(a):
        e=a-truth
        return np.sqrt(np.mean(np.sum(e[:,:3]**2,1))),np.sqrt(np.mean(np.sum(e[:,3:]**2,1)))
    pos,vel=metrics(p); bp,bvel=metrics(bv)
    detail=pd.DataFrame(dict(origin_utc=[r['origin'] for r in va],target_utc=[r['target'] for r in va],
        source_gp_id=[r['source'] for r in va],position_error_km=np.linalg.norm(p[:,:3]-truth[:,:3],axis=1),
        baseline_error_km=np.linalg.norm(bv[:,:3]-truth[:,:3],axis=1)))
    return dict(model=model,mode=mode,hidden=hidden,solver=solver if model=='elm' else 'Adam',
        ridge=ridge if model=='elm' else None,epochs=epochs if model=='lstm' else None,
        train=len(tr),validation=len(va),cutoff=str(cut),position_rmse_km=pos,velocity_rmse_km_s=vel,
        baseline_position_rmse_km=bp,baseline_velocity_rmse_km_s=bvel,fit_predict_seconds=elapsed,parameters=params),detail
