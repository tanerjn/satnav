"""ISS DOP853 + zonal gravity + RTN residual LSTM, one-step OEM evaluation."""
import time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.integrate import solve_ivp

MU=398600.4418
RE=6378.137
J={2:1.08262668e-3,3:-2.53265649e-6,4:-1.61962159e-6}

def acceleration(r, degrees=()):
    # Gradient of -mu/r * sum J_n (Re/r)^n P_n(z/r)
    # (positive gravitational potential convention).
    radius=np.linalg.norm(r)
    u=r[2]/radius
    unit=r/radius
    polynomials={2:((3*u*u-1)/2,3*u),
                 3:((5*u**3-3*u)/2,(15*u*u-3)/2),
                 4:((35*u**4-30*u*u+3)/8,(140*u**3-60*u)/8)}
    a=-MU*unit/radius**2
    for n in degrees:
        p,dp=polynomials[n]
        a+=MU/radius**2*J[n]*(RE/radius)**n*((n+1)*p*unit-dp*(np.array([0.,0.,1.])-u*unit))
    return a

def propagate(x, dt=240., method='DOP853', degrees=(), rtol=1e-11):
    def rhs(t,s):
        return np.r_[s[3:],acceleration(s[:3],degrees)]
    if method=='RK4':
        n=int(np.ceil(dt/30)); h=dt/n
        for _ in range(n):
            a=rhs(0,x); b=rhs(0,x+h*a/2); c=rhs(0,x+h*b/2); d=rhs(0,x+h*c)
            x=x+h*(a+2*b+2*c+d)/6
        return x,4*n
    sol=solve_ivp(rhs,(0,dt),x,method=method,rtol=rtol,atol=np.array([1e-9]*3+[1e-12]*3),t_eval=[dt])
    if not sol.success: raise RuntimeError(sol.message)
    return sol.y[:,-1],sol.nfev

def rtn(x):
    r=x[:3]/np.linalg.norm(x[:3])
    n=np.cross(x[:3],x[3:]); n/=np.linalg.norm(n)
    return np.column_stack([r,np.cross(n,r),n])

def rotate(x,q):
    return np.r_[q.T@x[:3],q.T@x[3:]]

def prepare(root, sequences=(8,24,48)):
    d=pd.read_csv(Path(root)/'data/iss/processed/nasa_iss_states.csv')
    t=pd.to_datetime(d.epoch_utc,utc=True,format='mixed')
    x=d[['x_m','y_m','z_m','vx_mps','vy_mps','vz_mps']].to_numpy(dtype=float)/1000
    if not t.is_monotonic_increasing or t.duplicated().any() or not np.isfinite(x).all():
        raise ValueError('Invalid OEM data')
    configs={'RK4':('RK4',()),'RK8':('DOP853',()),'RK8-J2':('DOP853',(2,)),'RK8-J234':('DOP853',(2,3,4))}
    base={k:np.full_like(x,np.nan) for k in configs}
    counts={k:np.zeros(len(x),int) for k in configs}
    times={k:np.zeros(len(x)) for k in configs}
    for i in range(1,len(x)):
        if (t.iloc[i]-t.iloc[i-1]).total_seconds()!=240: continue
        for k,(method,degrees) in configs.items():
            start=time.perf_counter()
            base[k][i],counts[k][i]=propagate(x[i-1],method=method,degrees=degrees)
            times[k][i]=time.perf_counter()-start
    b=base['RK8-J234']
    features=np.full((len(x),20),np.nan)
    for i in range(1,len(x)):
        if not np.isfinite(b[i]).all(): continue
        r,v=x[i,:3],x[i,3:]
        h=np.cross(r,v); radius=np.linalg.norm(r)
        e=np.cross(v,h)/MU-r/radius
        features[i]=np.r_[x[i],radius,np.linalg.norm(v),np.dot(r,v)/radius,
            np.dot(v,v)/2-MU/radius,h,e,rotate(x[i]-b[i],rtn(b[i]))][:20] if False else np.r_[x[i],radius,np.linalg.norm(v),np.dot(r,v)/radius,np.dot(v,v)/2-MU/radius,h,e,rotate(x[i]-b[i],rtn(b[i]))][:20]
    # Six state, four scalars, angular momentum, eccentricity, six residuals = 22.
    features=np.full((len(x),22),np.nan)
    for i in range(1,len(x)):
        if not np.isfinite(b[i]).all(): continue
        r,v=x[i,:3],x[i,3:]; h=np.cross(r,v); radius=np.linalg.norm(r)
        features[i]=np.r_[x[i],radius,np.linalg.norm(v),np.dot(r,v)/radius,
            np.dot(v,v)/2-MU/radius,h,np.cross(v,h)/MU-r/radius,rotate(x[i]-b[i],rtn(b[i]))]
    longest=max(sequences)
    ids=np.array([i for i in range(longest,len(x)) if np.isfinite(features[i-longest:i]).all() and np.isfinite(b[i]).all()])
    # Split by original state timeline, not by filtered sample count.
    cuts=(int(.6*len(x)),int(.8*len(x)))
    masks=[ids<cuts[0],(ids>=cuts[0])&(ids<cuts[1]),ids>=cuts[1]]
    if min(map(np.count_nonzero,masks))<10: raise ValueError('Insufficient contiguous samples')
    q=np.stack([rtn(b[i]) for i in ids])
    y=np.stack([rotate(x[i]-b[i],a) for i,a in zip(ids,q)])
    return dict(t=t,x=x,base=base,counts=counts,times=times,features=features,ids=ids,masks=masks,q=q,y=y)

def metrics(pred,truth):
    e=(pred-truth)*1000
    return dict(position_rmse_m=float(np.sqrt(np.mean(np.sum(e[:,:3]**2,axis=1)))),
                velocity_rmse_mps=float(np.sqrt(np.mean(np.sum(e[:,3:]**2,axis=1)))))

def run(data,out,sequences=(8,24,48),units=64,epochs=200,seed=42):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    ids=data['ids']; tr,va,te=data['masks']; truth=data['x'][ids]
    b=data['base']['RK8-J234'][ids]; q=data['q']; y=data['y']
    scale=np.maximum(np.sqrt(np.mean(y[tr]**2,axis=0)),1e-12)
    def decode(p,mask):
        z=p*scale; a=q[mask]
        return b[mask]+np.concatenate([np.einsum('nij,nj->ni',a,z[:,:3]),np.einsum('nij,nj->ni',a,z[:,3:])],axis=1)
    scores=[]; best=None
    for seq in sequences:
        X=np.stack([data['features'][i-seq:i] for i in ids])
        mean=X[tr].mean(axis=(0,1)); sd=np.maximum(X[tr].std(axis=(0,1)),1e-12)
        X=((X-mean)/sd).astype('float32')
        tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(seed)
        model=tf.keras.Sequential([tf.keras.Input(shape=X.shape[1:]),tf.keras.layers.LSTM(units,return_sequences=True),
            tf.keras.layers.Dropout(.1),tf.keras.layers.LSTM(units//2),tf.keras.layers.Dense(32,activation='tanh'),
            tf.keras.layers.Dense(6,kernel_initializer='zeros',bias_initializer='zeros')])
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3,clipnorm=1.),loss='mse')
        start=time.perf_counter()
        history=model.fit(X[tr],y[tr]/scale,validation_data=(X[va],y[va]/scale),epochs=epochs,batch_size=32,shuffle=False,verbose=0,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=20,restore_best_weights=True),tf.keras.callbacks.ReduceLROnPlateau(patience=8,factor=.5,min_lr=1e-6)])
        elapsed=time.perf_counter()-start
        pred=decode(model.predict(X[va],verbose=0),va)
        score=metrics(pred,truth[va])
        scores.append(dict(sequence=seq,epochs=len(history.history['loss']),training_seconds=elapsed,parameters=model.count_params(),**score))
        pd.DataFrame(history.history).to_csv(out/f'history_{seq}.csv',index=False)
        if best is None or score['position_rmse_m']<best[0]:
            best=(score['position_rmse_m'],seq)
            model.save(out/'selected.keras')
            np.savez(out/'scaling.npz',mean=mean,sd=sd,scale=scale,sequence=seq)
    pd.DataFrame(scores).to_csv(out/'validation.csv',index=False)
    seq=best[1]; model=tf.keras.models.load_model(out/'selected.keras')
    sc=np.load(out/'scaling.npz')
    X=np.stack([data['features'][i-seq:i] for i in ids[te]])
    start=time.perf_counter()
    p=decode(model.predict(((X-sc['mean'])/sc['sd']).astype('float32'),verbose=0),te)
    inference=time.perf_counter()-start
    results=[]; detail=pd.DataFrame({'target_utc':data['t'].iloc[ids[te]].astype(str).to_numpy()})
    for name,arr in {**{k:v[ids[te]] for k,v in data['base'].items()},'RK8-J234-LSTM':p}.items():
        results.append(dict(method=name,sequence=seq if name.endswith('LSTM') else None,
            samples=int(te.sum()),train_samples=int(tr.sum()),validation_samples=int(va.sum()),
            propagation_seconds=float(data['times'].get(name,data['times']['RK8-J234'])[ids[te]].sum()),
            force_evaluations=int(data['counts'].get(name,data['counts']['RK8-J234'])[ids[te]].sum()),
            inference_seconds=inference if name.endswith('LSTM') else None,**metrics(arr,truth[te])))
        detail[name+'_position_error_m']=1000*np.linalg.norm(arr[:,:3]-truth[te,:3],axis=1)
        detail[name+'_velocity_error_mps']=1000*np.linalg.norm(arr[:,3:]-truth[te,3:],axis=1)
    detail.to_csv(out/'test_per_forecast.csv',index=False)
    df=pd.DataFrame(results);df.to_csv(out/'test_metrics.csv',index=False)
    return df
