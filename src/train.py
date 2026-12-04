import argparse,json,logging,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_absolute_error,mean_squared_error,r2_score,
    precision_score,recall_score,f1_score,average_precision_score,brier_score_loss)
from src.model import LiveWeatherRainfallTransformer

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"v3_training_daily.csv"
MODEL_DIR=ROOT/"models"; REPORTS=ROOT/"reports"; LOGS=ROOT/"logs"
METEO=["temperature_2m_mean","relative_humidity_2m_mean","dew_point_2m_mean",
       "pressure_msl_mean","wind_speed_10m_mean","cloud_cover_mean","precipitation_probability_max"]
RAIN_THRESHOLD=.1
HISTORY=30; HORIZON=7
HIST_FEATURES=13; FUTURE_FEATURES=11

def cyc(dates):
    d=pd.DatetimeIndex(dates)
    return np.column_stack([np.sin(2*np.pi*d.dayofyear/365.25),np.cos(2*np.pi*d.dayofyear/365.25),
                            np.sin(2*np.pi*d.month/12),np.cos(2*np.pi*d.month/12)]).astype(np.float32)

def make_station_arrays(df,station_map):
    out={}
    for sid,g in df.groupby("station_id"):
        g=g.sort_values("date").drop_duplicates("date").set_index("date")
        idx=pd.date_range(g.index.min(),g.index.max(),freq="D")
        g=g.reindex(idx); g.index.name="date"
        out[str(sid)]=g
    return out

def make_windows(frames,train_fraction=.8):
    # The same station-wise chronological split is applied before fitting scalers.
    raw_hist=[]; raw_future=[]; y_occ=[]; y_amt=[]; ids=[]; dates=[]
    station_ids={sid:i for i,sid in enumerate(sorted(frames))}
    for sid,g in frames.items():
        rain=pd.to_numeric(g["rainfall_mm"],errors="coerce").to_numpy(float)
        met=g[METEO].apply(pd.to_numeric,errors="coerce").to_numpy(float)
        dateidx=g.index
        # Require complete meteo covariates in each history and future forecast window.
        for t in range(HISTORY,len(g)-HORIZON+1):
            h_rain=pd.to_numeric(g["precipitation_sum"],errors="coerce").to_numpy(float)[t-HISTORY:t]
            h_met=met[t-HISTORY:t]
            f_met=met[t:t+HORIZON]
            target=rain[t:t+HORIZON]
            if not np.isfinite(target).all(): continue
            if np.isfinite(h_met).mean()<.90 or np.isfinite(f_met).mean()<.90: continue
            if np.isfinite(h_rain).sum()<HISTORY//2: continue
            # Missing past rain is filled with training-neutral zero plus availability flag.
            h_obs=np.isfinite(h_rain)
            h_safe=np.where(h_obs,np.log1p(np.clip(h_rain,0,None)),0.0)
            h_met=np.where(np.isfinite(h_met),h_met,np.nan)
            # Future covariates must all be available; no future rainfall is used as input.
            h=np.column_stack([h_safe,h_obs.astype(float),h_met,cyc(dateidx[t-HISTORY:t])])
            f=np.column_stack([f_met,cyc(dateidx[t:t+HORIZON])])
            raw_hist.append(h); raw_future.append(f)
            y_occ.append((target>=RAIN_THRESHOLD).astype(np.float32))
            y_amt.append(np.log1p(np.clip(target,0,None)).astype(np.float32))
            ids.append(station_ids[sid]); dates.append(dateidx[t])
    if not raw_hist: raise RuntimeError("No complete training windows. Check archive coverage and missingness.")
    H=np.stack(raw_hist).astype(np.float32); F=np.stack(raw_future).astype(np.float32)
    YO=np.stack(y_occ); YA=np.stack(y_amt); ID=np.asarray(ids,np.int64); D=pd.to_datetime(dates)
    cutoff=D.min()+(D.max()-D.min())*train_fraction
    train=D<=cutoff; val=D>cutoff
    if train.sum()<50 or val.sum()<20: raise RuntimeError(f"Not enough windows after chronological split: train={train.sum()}, val={val.sum()}")
    # Impute missing meteorological values using TRAINING windows only.
    # Missing historical rainfall is already represented by its availability flag.
    # History columns: [rain_proxy, rain_available, 7 meteo, 4 calendar].
    # Future columns: [7 meteo, 4 calendar].
    H_train_flat=H[train].reshape(-1,H.shape[-1])
    F_train_flat=F[train].reshape(-1,F.shape[-1])
    h_medians=np.nanmedian(H_train_flat[:,2:9],axis=0)
    f_medians=np.nanmedian(F_train_flat[:,:7],axis=0)
    h_medians=np.where(np.isfinite(h_medians),h_medians,0.0)
    f_medians=np.where(np.isfinite(f_medians),f_medians,0.0)
    for j in range(7):
        H[:,:,j+2]=np.where(np.isfinite(H[:,:,j+2]),H[:,:,j+2],h_medians[j])
        F[:,:,j]=np.where(np.isfinite(F[:,:,j]),F[:,:,j],f_medians[j])

    # Reject any remaining invalid values before they reach PyTorch.
    for name,array in [("history features",H),("future features",F),
                       ("occurrence targets",YO),("amount targets",YA)]:
        if not np.isfinite(array).all():
            bad=int((~np.isfinite(array)).sum())
            raise RuntimeError(f"Non-finite values remain in {name}: {bad}. Check the prepared CSV.")

    # Fit all scalers on training windows only, preventing validation leakage.
    hs=StandardScaler().fit(H[train].reshape(-1,H.shape[-1]))
    fs=StandardScaler().fit(F[train].reshape(-1,F.shape[-1]))
    Hs=hs.transform(H.reshape(-1,H.shape[-1])).reshape(H.shape).astype(np.float32)
    Fs=fs.transform(F.reshape(-1,F.shape[-1])).reshape(F.shape).astype(np.float32)
    if not np.isfinite(Hs).all() or not np.isfinite(Fs).all():
        raise RuntimeError("Feature scaling produced NaN or infinite values; inspect training data ranges.")
    return Hs[train],Fs[train],YO[train],YA[train],ID[train],Hs[val],Fs[val],YO[val],YA[val],ID[val],station_ids,hs,fs,D[train],D[val]

def regmetrics(y,p):
    return {"MAE_mm":float(mean_absolute_error(y,p)),
            "RMSE_mm":float(np.sqrt(mean_squared_error(y,p))),
            "R2":float(r2_score(y,p)) if len(np.unique(y))>1 else None}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--epochs",type=int,default=10); ap.add_argument("--batch-size",type=int,default=128); args=ap.parse_args()
    for d in [MODEL_DIR,REPORTS,LOGS]: d.mkdir(exist_ok=True)
    logging.basicConfig(filename=LOGS/"v3_training.log",level=logging.INFO,format="%(asctime)s %(message)s")
    if not DATA.exists(): raise FileNotFoundError("Run python -m src.prepare_training_data first.")
    df=pd.read_csv(DATA,parse_dates=["date"],dtype={"station_id":str})
    frames=make_station_arrays(df,{})
    (htr,ftr,otr,atr,itr,hva,fva,ova,ava,iva,sids,hs,fs,dtr,dva)=make_windows(frames)
    print(f"Windows train={len(htr)} validation={len(hva)} stations={len(sids)}")
    print(f"Rain event rate train={otr.mean():.3f}, validation={ova.mean():.3f}")
    if abs(float(otr.mean())-float(ova.mean()))>0.15:
        print("WARNING: Training and validation rainfall-event rates differ substantially. Treat validation metrics cautiously; this may reflect seasonal or temporal distribution shift.")
    for name,array in [("train history",htr),("train future",ftr),("validation history",hva),("validation future",fva),
                       ("train occurrence",otr),("train amount",atr),("validation occurrence",ova),("validation amount",ava)]:
        if not np.isfinite(array).all():
            raise RuntimeError(f"{name} contains NaN or infinite values after preprocessing.")
    torch.manual_seed(42); np.random.seed(42); torch.set_num_threads(4)
    pos=max(1,min(20,float((otr.size-otr.sum())/max(otr.sum(),1))))
    bce=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos,dtype=torch.float32))
    smooth=nn.SmoothL1Loss(reduction="none")
    ds=TensorDataset(torch.tensor(htr),torch.tensor(ftr),torch.tensor(itr),
                     torch.tensor(otr),torch.tensor(atr))
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=True,num_workers=0)
    model=LiveWeatherRainfallTransformer(len(sids),history_features=HIST_FEATURES,future_features=FUTURE_FEATURES,history_len=HISTORY,horizon=HORIZON).cpu()
    opt=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=1e-4)
    vh=torch.tensor(hva); vf=torch.tensor(fva); vi=torch.tensor(iva)
    vo=torch.tensor(ova); va=torch.tensor(ava)
    best=float("inf"); state=None; patience=0
    for ep in range(1,args.epochs+1):
        model.train(); losses=[]
        for hb,fb,ib,ob,ab in loader:
            opt.zero_grad(set_to_none=True)
            logits,amount=model(hb,fb,ib)
            if not torch.isfinite(logits).all() or not torch.isfinite(amount).all():
                raise RuntimeError("Model produced NaN/Inf outputs. Check input data and model numerical stability.")
            lo=bce(logits,ob)
            mask=ob>=.5
            la=smooth(amount[mask],ab[mask]).mean() if mask.any() else torch.tensor(0.)
            loss=lo+la
            if not torch.isfinite(loss):
                raise RuntimeError("Training loss became NaN/Inf. Training stopped before saving an invalid checkpoint.")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step(); losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            vl,va0=model(vh,vf,vi)
            if not torch.isfinite(vl).all() or not torch.isfinite(va0).all():
                raise RuntimeError("Validation model outputs contain NaN/Inf values.")
            vm=vo>=.5
            vloss_tensor=bce(vl,vo)+(smooth(va0[vm],va[vm]).mean() if vm.any() else 0.)
            if not torch.isfinite(vloss_tensor):
                raise RuntimeError("Validation loss became NaN/Inf.")
            vloss=float(vloss_tensor)
        print(f"Epoch {ep}/{args.epochs}: train={np.mean(losses):.4f} val={vloss:.4f}")
        logging.info("epoch=%d train=%f val=%f",ep,np.mean(losses),vloss)
        if vloss<best:
            best=vloss; patience=0; state={k:v.detach().clone() for k,v in model.state_dict().items()}
        else:
            patience+=1
            if patience>=3: print("Early stopping"); break
    if state is None: raise RuntimeError("Training failed to produce a checkpoint.")
    model.load_state_dict(state); model.eval()
    with torch.no_grad(): logits,amount=model(vh,vf,vi)
    probs=torch.sigmoid(logits).numpy(); amtlog=amount.numpy()
    # Probability threshold fixed at 0.5 here; tune only on a dedicated validation fold in future experiments.
    pred_occ=(probs>=.5).astype(int).reshape(-1)
    y_occ_grid=ova.astype(int)
    y_occ=y_occ_grid.reshape(-1)
    probs_flat=probs.reshape(-1)
    occ={"precision":float(precision_score(y_occ,pred_occ,zero_division=0)),
         "recall":float(recall_score(y_occ,pred_occ,zero_division=0)),
         "F1":float(f1_score(y_occ,pred_occ,zero_division=0)),
         "Brier":float(brier_score_loss(y_occ,probs_flat)),
         "PR_AUC":float(average_precision_score(y_occ,probs_flat)) if len(np.unique(y_occ))>1 else None}
    cond=np.expm1(np.maximum(0,amtlog))
    expected=probs*cond
    target_mm=np.expm1(ava)
    rainy=y_occ_grid>=1
    expected_metrics=regmetrics(target_mm.reshape(-1),expected.reshape(-1))
    rainy_metrics=regmetrics(target_mm[rainy].reshape(-1),cond[rainy].reshape(-1)) if rainy.any() else {}
    ck={"state_dict":state,"station_ids":sids,"station_names":{str(k):str(k) for k in sids},
        "history_len":HISTORY,"horizon":HORIZON,"history_features":HIST_FEATURES,
        "future_features":FUTURE_FEATURES,"history_scaler_mean":hs.mean_.tolist(),
        "history_scaler_scale":hs.scale_.tolist(),"future_scaler_mean":fs.mean_.tolist(),
        "future_scaler_scale":fs.scale_.tolist(),"rain_threshold_mm":RAIN_THRESHOLD,
        "metrics":{"occurrence":occ,"expected_rainfall":expected_metrics,
                   "rainy_day_conditional_amount":rainy_metrics},
        "train_windows":len(htr),"validation_windows":len(hva),
        "validation_start":str(pd.Timestamp(dva.min()).date()),
        "validation_end":str(pd.Timestamp(dva.max()).date()),
        "trained_at":time.strftime("%Y-%m-%d %H:%M:%S"),"model_data":"Open-Meteo historical forecast archive precipitation proxy + meteorological covariates; supplied station-gauge rainfall labels"}
    torch.save(ck,MODEL_DIR/"v3_live_weather_transformer.pt")
    (REPORTS/"v3_metrics.json").write_text(json.dumps(ck["metrics"],indent=2),encoding="utf-8")
    print("Saved models/v3_live_weather_transformer.pt")
    print(json.dumps(ck["metrics"],indent=2))

if __name__=="__main__": main()
