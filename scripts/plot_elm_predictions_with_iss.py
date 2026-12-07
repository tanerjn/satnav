"""Actual ELM predictions: ISS 72h fitting and free-run, plus saved Starlink ELM tests.

One-step predictions use observed input states; free-run predictions never reset
to subsequent reference states. These are different experiments and labelled so.
"""
import argparse
import csv
import json
from pathlib import Path
from datetime import datetime,timezone
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from satnav.elm_model import ELM
from satnav.dynamics import rk4_step
from satnav.iss_oem_parser import parse_oem_text
from satnav.evaluation import state_rmse

DT=240.;HORIZONS=[6,12,24,48,72]
COLORS={'Direct ELM':'#3277b3','Physics-residual ELM':'#d36a23','Two-body RK4':'#6c787b'}


def train(states,indices,residual,solver):
    X=states[indices]
    base=np.array([rk4_step(0.,s,DT) for s in X]) if residual else X
    Y=states[indices+1]-base
    xm,xs=X.mean(0),X.std(0);ym,ys=Y.mean(0),Y.std(0)
    xs=np.where(xs<1e-12,1,xs);ys=np.where(ys<1e-12,1,ys)
    model=ELM(hidden=128,seed=42,solver=solver,ridge=1e-4).fit((X-xm)/xs,(Y-ym)/ys)
    def step(s):
        correction=model.predict(((s-xm)/xs)[None,:])[0]*ys+ym
        return (rk4_step(0.,s,DT) if residual else s)+correction
    return step,dict(W=model.W,bias=model.bias,beta=model.beta,x_mean=xm,x_scale=xs,y_mean=ym,y_scale=ys)


def rollout(step,initial,count):
    result=[];s=initial.copy();failure=None
    for index in range(count):
        try:
            s=step(s)
            if not np.isfinite(s).all():raise ValueError('nonfinite predicted state')
        except (ValueError,FloatingPointError) as exc:
            failure=dict(step=index+1,hours=(index+1)*DT/3600,reason=str(exc));break
        result.append(s.copy())
    return np.asarray(result).reshape(-1,6),failure


def rtn_error(pred,truth):
    radial=truth[:,:3]/np.linalg.norm(truth[:,:3],axis=1)[:,None]
    normal=np.cross(truth[:,:3],truth[:,3:]);normal/=np.linalg.norm(normal,axis=1)[:,None]
    along=np.cross(normal,radial);delta=pred[:,:3]-truth[:,:3]
    return np.column_stack([np.sum(delta*axis,axis=1) for axis in (radial,along,normal)])


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',default='results/elm_comparison_with_iss_v1');args=parser.parse_args()
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Use a fresh output directory')
    epochs,states=parse_oem_text(ROOT/'data/iss/nasa_oem/ISS.OEM_J2K_EPH.txt')
    # OEM metadata declares UTC; never interpret its offset-free strings as local time.
    times=np.array([datetime.fromisoformat(t).replace(tzinfo=timezone.utc).timestamp() for t in epochs])
    begin=times[0];origin=begin+72*3600
    fit=np.flatnonzero((times[:-1]>=begin)&(times[1:]<=origin)&(np.abs(np.diff(times)-DT)<=.01))
    initial_index=int(np.argmin(np.abs(times-origin)))
    if abs(times[initial_index]-origin)>.01:raise ValueError('No exact forecast origin')
    # Evaluate regular grid points only; inserted irregular OEM records are not interpolated.
    target_times=origin+np.arange(1,1081)*DT
    ref_indices=np.searchsorted(times,target_times)
    if not np.all(np.abs(times[ref_indices]-target_times)<=.01):raise ValueError('Missing reference grid epoch')
    truth=states[ref_indices];hours=(target_times-origin)/3600
    evaluation=np.flatnonzero((times[:-1]>=origin)&(times[1:]<=origin+72*3600)&(np.abs(np.diff(times)-DT)<=.01))
    models={};params={}
    for name,residual,solver in [('Direct ELM',False,'qr'),('Physics-residual ELM',True,'qr'),('Residual ELM SVD',True,'svd')]:
        models[name],params[name]=train(states,fit,residual,solver)
        np.savez(out/(name.lower().replace(' ','_')+'_parameters.npz'),**params[name])
    models['Two-body RK4']=lambda s:rk4_step(0.,s,DT)
    predictions={};failures={};one_step={};summary=[];detail=[];endpoint=[]
    for name,step in models.items():
        predictions[name],failures[name]=rollout(step,states[initial_index],1080)
        predicted=predictions[name];n=len(predicted)
        err=np.linalg.norm(predicted[:,:3]-truth[:n,:3],axis=1)
        for k,(s,e) in enumerate(zip(predicted,err)):
            row=dict(model=name,hours_after_origin=float(hours[k]),epoch_utc=datetime.fromtimestamp(target_times[k],timezone.utc).isoformat(),
                x_m=float(s[0]),y_m=float(s[1]),z_m=float(s[2]),vx_mps=float(s[3]),vy_mps=float(s[4]),vz_mps=float(s[5]),position_error_m=float(e))
            detail.append(row)
        summary.append(dict(model=name,evaluation='free_running_72h',**state_rmse(predicted,truth[:n]),samples=n,
                            endpoint_error_m=float(err[-1]),complete_horizon=n==1080))
        for h in HORIZONS:
            k=int(h*3600/DT)-1
            endpoint.append(dict(model=name,horizon_hours=h,position_error_km=float(err[k]/1000) if k<n else None))
        if name!='Residual ELM SVD':
            one_step[name]=np.array([step(s) for s in states[evaluation]])
            summary.append(dict(model=name,evaluation='one_step_240s_observed_inputs',
                **state_rmse(one_step[name],states[evaluation+1]),samples=len(evaluation)))
    fig,axes=plt.subplots(2,2,figsize=(13,8.5),constrained_layout=True)
    for name in COLORS:
        pred=predictions[name];err=np.linalg.norm(pred[:,:3]-truth[:len(pred),:3],axis=1)/1000
        axes[0,0].semilogy(hours[:len(pred)],err,color=COLORS[name],label=name)
    axes[0,0].set(title='ISS: free-running error after a 72 h training window',ylabel='3D position error (km)');axes[0,0].legend(fontsize=9)
    n=len(predictions['Physics-residual ELM']);ric=rtn_error(predictions['Physics-residual ELM'],truth[:n])/1000
    for k,label in enumerate(['Radial','Along-track','Cross-track']):axes[0,1].plot(hours[:n],ric[:,k],label=label,lw=1)
    axes[0,1].set(title='Physics-residual ELM: free-running RTN errors',ylabel='Signed error (km)');axes[0,1].legend(fontsize=9)
    for name,style in [('Physics-residual ELM','-'),('Residual ELM SVD','--')]:
        pred=predictions[name];err=np.linalg.norm(pred[:,:3]-truth[:len(pred),:3],axis=1)/1000
        axes[1,0].semilogy(hours[:len(pred)],err,style,label='QR' if name=='Physics-residual ELM' else 'SVD')
    axes[1,0].set(title='Same residual ELM: QR versus SVD output-layer solve',ylabel='3D position error (km)');axes[1,0].legend(fontsize=9)
    for name in COLORS:
        rows=[r for r in endpoint if r['model']==name and r['position_error_km'] is not None]
        axes[1,1].semilogy([r['horizon_hours'] for r in rows],[r['position_error_km'] for r in rows],'-o',color=COLORS[name],label=name)
    axes[1,1].set(title='Forecast endpoint error: same origin, no state resets',ylabel='3D position error (km)');axes[1,1].legend(fontsize=9)
    for ax in axes.flat:ax.set_xlabel('Hours after forecast origin');ax.grid(alpha=.25)
    fig.suptitle('Actual ISS ELM forecasts — 128 neurons, ridge 1e-4, seed 42\nTrain 9–12 Nov 2026; forecast 12–15 Nov 2026; reference: NASA operational OEM',fontsize=13)
    fig.savefig(out/'iss_elm_predictions.png',dpi=180);fig.savefig(out/'iss_elm_predictions.pdf');plt.close(fig)
    # Directly expose how observed-state inputs differ from genuine free-run prediction.
    fig,axes=plt.subplots(2,1,figsize=(12,8),constrained_layout=True)
    step_hours=(times[evaluation+1]-origin)/3600
    for name in COLORS:
        err=np.linalg.norm(one_step[name][:,:3]-states[evaluation+1,:3],axis=1)
        axes[0].semilogy(step_hours,err,color=COLORS[name],label=name)
        p=predictions[name];err=np.linalg.norm(p[:,:3]-truth[:len(p),:3],axis=1)/1000
        axes[1].semilogy(hours[:len(p)],err,color=COLORS[name],label=name)
    axes[0].set(title='One-step: each input is an observed OEM state (240 s ahead)',ylabel='Position error (m)')
    axes[1].set(title='Free-running: one initial state; subsequent inputs are model predictions',ylabel='Position error (km)')
    for ax in axes:ax.set_xlabel('Hours into evaluation window');ax.legend();ax.grid(alpha=.25)
    fig.suptitle('ISS ELM — one-step accuracy is not 72-hour forecast accuracy')
    fig.savefig(out/'iss_one_step_vs_free_running.png',dpi=180);fig.savefig(out/'iss_one_step_vs_free_running.pdf');plt.close(fig)
    # Include the existing Starlink ELM predictions; do not invent dense trajectories from endpoint errors.
    star=ROOT/'results/starlink/44714/phase2_v2_qr_64n'
    star_metrics=[r for r in csv.DictReader((star/'elm_metrics.csv').open()) if r['status']=='ok' and float(r['horizon_hours'])<=72]
    star_cases=[r for r in csv.DictReader((star/'elm_per_forecast.csv').open()) if float(r['horizon_hours'])==24]
    fig,axes=plt.subplots(2,2,figsize=(14,9),constrained_layout=True)
    for column,label,color in [('sgp4_rmse_km','SGP4','#6c787b'),('direct_elm_rmse_km','Direct ELM','#3277b3'),('residual_elm_rmse_km','Residual ELM (alpha=0)','#d36a23')]:
        axes[0,0].semilogy([float(r['horizon_hours']) for r in star_metrics],[float(r[column]) for r in star_metrics],'-o',label=label,color=color)
    axes[0,0].set(title='STARLINK-1008: recorded held-out ELM forecasts',xlabel='Forecast horizon (h)',ylabel='Test 3D position RMSE (km)')
    dates=[datetime.fromisoformat(r['origin_utc']) for r in star_cases]
    for column,label,color in [('sgp4_error_km','SGP4','#6c787b'),('direct_elm_error_km','Direct ELM','#3277b3'),('residual_elm_error_km','Residual ELM (alpha=0)','#d36a23')]:
        axes[0,1].semilogy(dates,[float(r[column]) for r in star_cases],'.-',label=label,color=color,lw=1)
    axes[0,1].xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    axes[0,1].set(title='STARLINK-1008: individual 24 h forecast errors',xlabel='Forecast origin (UTC)',ylabel='3D position error (km)')
    for name in ['Direct ELM','Physics-residual ELM']:
        err=np.linalg.norm(one_step[name][:,:3]-states[evaluation+1,:3],axis=1)
        axes[1,0].semilogy(step_hours,err,color=COLORS[name],label=name)
        vals=[r for r in endpoint if r['model']==name and r['position_error_km'] is not None]
        axes[1,1].semilogy([r['horizon_hours'] for r in vals],[r['position_error_km'] for r in vals],'-o',color=COLORS[name],label=name)
    axes[1,0].set(title='ISS: newly computed one-step ELM errors',xlabel='Hours into evaluation window',ylabel='Position error (m)')
    axes[1,1].set(title='ISS: newly computed free-running ELM errors',xlabel='Forecast horizon (h)',ylabel='Endpoint position error (km)')
    for ax in axes.flat:ax.legend(fontsize=8);ax.grid(alpha=.25)
    fig.suptitle('ELM predictions including ISS — different evaluation protocols, shown separately\nStarlink reference: later TLE-derived estimates; ISS reference: NASA operational OEM',fontsize=13)
    fig.savefig(out/'elm_comparison_with_iss.png',dpi=180);fig.savefig(out/'elm_comparison_with_iss.pdf');plt.close(fig)
    write_csv(out/'iss_predicted_states.csv',detail);write_csv(out/'iss_metrics.csv',summary);write_csv(out/'iss_horizon_errors.csv',endpoint)
    np.savez(out/'iss_reference_states.npz',timestamps=target_times,states=truth)
    metadata=dict(source_commit='82adce38f9653640c5d910245b6eed0f3501e071',
        training_start=datetime.fromtimestamp(begin,timezone.utc).isoformat(),forecast_origin=datetime.fromtimestamp(origin,timezone.utc).isoformat(),
        dt_seconds=DT,training_pairs=len(fit),forecast_steps=1080,hidden=128,ridge=1e-4,seed=42,
        protocols=dict(ISS='New 72h fit / 72h free-run plus separate one-step evaluation; fixed existing hyperparameters.',
            Starlink='Existing 44714 v2 QR64 held-out endpoint forecasts; source CSVs retained.'),
        limitations=['NASA OEM is a single operational ephemeris product, not independent measured truth.',
            'This ISS 72h training subset differs from the earlier 80%-refit model reporting 7.35m one-step RMSE.',
            'Hyperparameters reused from existing work; this retrospective diagnostic is not a new untouched final test.',
            'Residual ELM uses a two-body RK4 baseline, not SGP4; Starlink residual ELM corrects SGP4.',
            'SGP4 omitted from new ISS comparison: no refreshed, publication-time-audited ISS TLE catalog is available for this window.',
            'Separate axes and units: one-step errors in meters; multi-hour free-run errors in kilometers.',
            'Starlink residual alpha is zero at all displayed horizons, so its residual ELM curve equals SGP4.'],
        failures=failures,metrics=summary)
    (out/'summary.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(dict(output_dir=str(out.resolve()),metrics=summary,failures=failures),indent=2))


if __name__=='__main__':main()
