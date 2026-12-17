"""Causal Starlink TLE endpoint experiments, km and km/s internally."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from sgp4.api import Satrec, jday
from .iss_rk8_j234_lstm import propagate, rtn, rotate, metrics

def state(s,t):
    jd,fr=jday(t.year,t.month,t.day,t.hour,t.minute,t.second+t.microsecond/1e6)
    err,r,v=s.sgp4(jd,fr)
    if err: raise ValueError(f'SGP4 error {err}')
    return np.r_[r,v]

def propagate_drag(x, dt, cd_area_mass=0.02):
    """Nominal exponential atmosphere; km, km/s internally, SI drag coefficient."""
    from scipy.integrate import solve_ivp
    from .iss_rk8_j234_lstm import acceleration, RE
    omega=np.array([0.,0.,7.292115e-5])
    def rhs(t,s):
        r,v=s[:3],s[3:]
        altitude=np.linalg.norm(r)-RE
        rho=2e-13*np.exp(np.clip(-(altitude-550.)/60.,-50.,50.))
        relative=v-np.cross(omega,r)
        drag=-500.*rho*cd_area_mass*np.linalg.norm(relative)*relative
        return np.r_[v,acceleration(r,(2,3,4))+drag]
    sol=solve_ivp(rhs,(0,dt),x,method='DOP853',rtol=1e-11,
                  atol=np.array([1e-9]*3+[1e-12]*3),t_eval=[dt])
    if not sol.success or not np.isfinite(sol.y).all():
        raise RuntimeError('Drag propagation failed: '+sol.message)
    return sol.y[:,-1],sol.nfev

def prepare(root,norad=44714,sequence=8,horizons=(240/3600,1,6,12,24), mixed=False, drag=False, constellation='starlink'):
    root=Path(root)
    if constellation == 'orbcomm':
        d=pd.read_csv(root/f'data/orbcomm/processed/{norad}/tle_catalog.csv',dtype={'gp_id':str})
        d=d.drop_duplicates('gp_id').sort_values(['epoch_utc','creation_utc'])
        catalog=root/f'data/orbcomm/processed_mix/{norad}'
        catalog.mkdir(parents=True,exist_ok=True)
        d.to_csv(catalog/'tle_catalog.csv',index=False)
        mixed=True
    elif mixed:
        import json
        raw=json.loads((root/'data/starlink/starlink_mix.json').read_text())
        d=pd.DataFrame([x for x in raw if int(x['NORAD_CAT_ID'])==norad])
        d=d.rename(columns={'EPOCH':'epoch_utc','CREATION_DATE':'creation_utc','GP_ID':'gp_id','TLE_LINE1':'tle_line1','TLE_LINE2':'tle_line2'})
        d['gp_id']=d.gp_id.astype(str)
        d=d.drop_duplicates('gp_id').sort_values(['epoch_utc','creation_utc'])
        catalog=root/f'data/starlink/processed_mix/{norad}'
        catalog.mkdir(parents=True,exist_ok=True)
        d.to_csv(catalog/'tle_catalog.csv',index=False)
    else:
        d=pd.read_csv(root/f'data/starlink/processed/{norad}/tle_catalog.csv',dtype={'gp_id':str})
    for k in ('epoch','creation'):
        d[k]=pd.to_datetime(d[k+'_utc'],utc=True,format='mixed')
    d['sat']=[Satrec.twoline2rv(a,b) for a,b in zip(d.tle_line1,d.tle_line2)]
    lookup={(r.gp_id,r.epoch):r for r in d.itertuples()}
    if mixed:
        records=[]
        for origin in sorted(set(d[['epoch','creation']].max(axis=1))):
            available=d[(d.creation<=origin)&(d.epoch<=origin)]
            if available.empty: continue
            source=available.sort_values(['epoch','creation']).iloc[-1]
            for h in horizons:
                target=origin+pd.Timedelta(seconds=round(h*3600))
                candidates=d[(d.creation>=target)&(d.creation>origin)].copy()
                candidates['offset']=(candidates.epoch-target).abs()
                candidates=candidates[candidates.offset<=pd.Timedelta(hours=3)]
                if candidates.empty: continue
                ref=candidates.sort_values(['offset','creation']).iloc[0]
                records.append(dict(origin_utc=origin,target_utc=target,horizon_hours=h,
                    source_gp_id=source.gp_id,source_epoch_utc=source.epoch,
                    reference_gp_id=ref.gp_id,reference_epoch_utc=ref.epoch))
        c=pd.DataFrame(records)
        if c.empty: raise RuntimeError('No eligible mixed-data forecast cases')
        c.to_csv(catalog/'forecast_cases.csv',index=False)
    else:
        c=pd.read_csv(root/f'results/starlink/{norad}/phase1_corrected/sgp4_per_forecast.csv',dtype={'source_gp_id':str,'reference_gp_id':str})
    for k in ('origin','target','source_epoch','reference_epoch'):
        c[k]=pd.to_datetime(c[k+'_utc'],utc=True,format='mixed')
    # Generate exact four-minute targets from the existing forecast origins.
    # Use the same three-hour reference epoch tolerance as Phase 1.
    short=240/3600
    if not mixed and any(np.isclose(h,short) for h in horizons):
        extra=[]
        for origin,g in c.groupby('origin'):
            target=origin+pd.Timedelta(seconds=240)
            available=d[(d.creation<=origin)&(d.epoch<=origin)]
            if available.empty: continue
            source=available.sort_values(['epoch','creation']).iloc[-1]
            candidates=d[(d.creation>=target)&(d.creation>origin)].copy()
            candidates['offset']=(candidates.epoch-target).abs()
            candidates=candidates[candidates.offset<=pd.Timedelta(hours=3)]
            if candidates.empty: continue
            ref=candidates.sort_values(['offset','creation']).iloc[0]
            extra.append(dict(origin=origin,target=target,horizon_hours=short,
                source_gp_id=source.gp_id,source_epoch=source.epoch,
                reference_gp_id=ref.gp_id,reference_epoch=ref.epoch))
        c=c[~np.isclose(c.horizon_hours,short)]
        if extra: c=pd.concat([c,pd.DataFrame(extra)],ignore_index=True)
    origins=sorted(c.origin.unique())
    cut1,cut2=origins[int(.6*len(origins))],origins[int(.8*len(origins))]
    configs={'RK4':('RK4',()),'RK8':('DOP853',()),'RK8-J2':('DOP853',(2,)),'RK8-J234':('DOP853',(2,3,4))}
    if mixed: configs['RK8-J23']=('DOP853',(2,3))
    rows=[]; skipped=[]
    for r in c[c.horizon_hours.isin(horizons)].sort_values('origin').itertuples():
        s=lookup[(r.source_gp_id,r.source_epoch)]
        ref=lookup[(r.reference_gp_id,r.reference_epoch)]
        if s.creation>r.origin or s.epoch>r.origin or ref.creation<r.target or ref.creation<=r.origin:
            raise ValueError('Invalid forecast availability')
        if abs((r.target-r.origin).total_seconds()-3600*r.horizon_hours)>1e-3:
            raise ValueError('Incorrect forecast horizon')
        split='train' if r.origin<cut1 else 'validation' if r.origin<cut2 else 'test'
        if (split=='train' and ref.creation>=cut1) or (split=='validation' and ref.creation>=cut2):
            continue
        hist=d[(d.creation<=r.origin)&(d.epoch<=r.origin)].sort_values(['epoch','creation']).drop_duplicates('epoch',keep='last').tail(sequence+1)
        if len(hist)<sequence+1: continue
        try:
            features=[]
            h=list(hist.itertuples())
            for prev,cur in zip(h[:-1],h[1:]):
                x=state(cur.sat,cur.epoch)
                old=state(prev.sat,cur.epoch)
                # Both TLEs are published by forecast origin.
                features.append(np.r_[x,rotate(x-old,rtn(old)),cur.sat.bstar,cur.sat.no_kozai,
                    cur.sat.ecco,cur.sat.inclo,(cur.epoch-prev.epoch).total_seconds()/3600,
                    (cur.creation-cur.epoch).total_seconds()/3600,(r.origin-cur.epoch).total_seconds()/3600,
                    r.horizon_hours])
            x0=state(s.sat,r.origin); truth=state(ref.sat,r.target)
            start=time.perf_counter(); base={'SGP4':state(s.sat,r.target)}
            times={'SGP4':time.perf_counter()-start}; counts={'SGP4':0}
            for name,(method,degrees) in configs.items():
                start=time.perf_counter()
                base[name],counts[name]=propagate(x0,dt=r.horizon_hours*3600,method=method,degrees=degrees)
                times[name]=time.perf_counter()-start
            if drag:
                start=time.perf_counter()
                base['RK8-J234-Drag'],counts['RK8-J234-Drag']=propagate_drag(x0,r.horizon_hours*3600)
                times['RK8-J234-Drag']=time.perf_counter()-start
            rows.append(dict(origin=r.origin,target=r.target,available=ref.creation,source=r.source_gp_id,
                reference=r.reference_gp_id,horizon=r.horizon_hours,split=split,features=np.array(features),
                truth=truth,base=base,times=times,counts=counts))
        except (ValueError,RuntimeError) as e:
            skipped.append(dict(origin=r.origin,horizon=r.horizon_hours,error=str(e)))
    return rows,skipped,(str(cut1),str(cut2))

def run(rows,out,units=32,epochs=100,seed=42):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    results=[]; details=[]; validation=[]; skipped=[]
    for horizon in sorted({r['horizon'] for r in rows}):
        g=[r for r in rows if r['horizon']==horizon]
        tr,va,te=[np.array([r['split']==s for r in g]) for s in ('train','validation','test')]
        if min(tr.sum(),va.sum(),te.sum())<10:
            skipped.append(dict(horizon=horizon,train=int(tr.sum()),validation=int(va.sum()),test=int(te.sum())))
            continue
        truth=np.stack([r['truth'] for r in g])
        X=np.stack([r['features'] for r in g])
        mean=X[tr].mean((0,1)); sd=np.maximum(X[tr].std((0,1)),1e-12)
        X=((X-mean)/sd).astype('float32')
        predictions={k:np.stack([r['base'][k] for r in g])[te] for k in g[0]['base']}
        timings={}; gates={}
        for name in ('RK8-J234','SGP4') + (('RK8-J234-Drag',) if 'RK8-J234-Drag' in g[0]['base'] else ()):
            b=np.stack([r['base'][name] for r in g])
            q=np.stack([rtn(x) for x in b])
            y=np.stack([rotate(a-z,m) for a,z,m in zip(truth,b,q)])
            scale=np.maximum(np.sqrt(np.mean(y[tr]**2,axis=0)),1e-12)
            tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(seed)
            model=tf.keras.Sequential([tf.keras.Input(shape=X.shape[1:]),
                tf.keras.layers.LSTM(units,return_sequences=True),tf.keras.layers.Dropout(.1),
                tf.keras.layers.LSTM(units//2),tf.keras.layers.Dense(32,activation='tanh'),
                tf.keras.layers.Dense(6,kernel_initializer='zeros',bias_initializer='zeros')])
            model.compile(optimizer=tf.keras.optimizers.Adam(1e-3,clipnorm=1.),loss='mse')
            start=time.perf_counter()
            hist=model.fit(X[tr],y[tr]/scale,validation_data=(X[va],y[va]/scale),epochs=epochs,
                batch_size=16,shuffle=False,verbose=0,callbacks=[tf.keras.callbacks.EarlyStopping(patience=15,restore_best_weights=True),
                tf.keras.callbacks.ReduceLROnPlateau(patience=5,factor=.5,min_lr=1e-6)])
            train_seconds=time.perf_counter()-start
            def correction(mask):
                z=model.predict(X[mask],verbose=0)*scale
                return np.concatenate([np.einsum('nij,nj->ni',q[mask],z[:,:3]),np.einsum('nij,nj->ni',q[mask],z[:,3:])],axis=1)
            dv=correction(va)
            alpha=min((0.,.25,.5,.75,1.),key=lambda a:metrics(b[va]+a*dv,truth[va])['position_rmse_m'])
            start=time.perf_counter(); dt=correction(te); infer=time.perf_counter()-start
            predictions[name+'-LSTM']=b[te]+dt
            predictions[name+'-LSTM-gated']=b[te]+alpha*dt
            for suffix in ('-LSTM','-LSTM-gated'):
                timings[name+suffix]=(train_seconds,infer,model.count_params())
            gates[name+'-LSTM-gated']=alpha
            validation.append(dict(horizon=horizon,baseline=name,alpha=alpha,epochs=len(hist.history['loss']),
                **metrics(b[va]+alpha*dv,truth[va])))
            tag=f'{horizon:g}h_{name}'
            model.save(out/f'{tag}.keras')
            np.savez(out/f'{tag}_scaling.npz',mean=mean,sd=sd,scale=scale,alpha=alpha)
            pd.DataFrame(hist.history).to_csv(out/f'{tag}_history.csv',index=False)
        for name,p in predictions.items():
            parent=name.split('-LSTM')[0]
            testrows=[r for r,m in zip(g,te) if m]
            train_s,infer_s,params=timings.get(name,(0,0,0))
            results.append(dict(horizon=horizon,method=name,train=int(tr.sum()),validation=int(va.sum()),test=int(te.sum()),
                alpha=gates.get(name,1 if '-LSTM' in name else 0),training_seconds=train_s,inference_seconds=infer_s,parameters=params,
                propagation_seconds=sum(r['times'][parent] for r in testrows),force_evaluations=sum(r['counts'][parent] for r in testrows),
                **metrics(p,truth[te])))
            for r,e in zip(testrows,(p-truth[te])*1000):
                details.append(dict(horizon=horizon,method=name,origin=r['origin'],target=r['target'],source=r['source'],reference=r['reference'],
                    position_error_m=np.linalg.norm(e[:3]),velocity_error_mps=np.linalg.norm(e[3:])))
    df=pd.DataFrame(results)
    df.to_csv(out/'test_metrics.csv',index=False)
    pd.DataFrame(details).to_csv(out/'test_per_forecast.csv',index=False)
    pd.DataFrame(validation).to_csv(out/'validation.csv',index=False)
    pd.DataFrame(skipped).to_csv(out/'insufficient_samples.csv',index=False)
    return df
