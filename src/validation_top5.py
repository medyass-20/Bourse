"""Analyse CPU des quatre validations QuantPilot : python -m src.validation_top5."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import feature_columns
from src.quantpilot import fit, next_sessions, ranking


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/validation_top5"
PANEL = ROOT / "data/processed/dataset.parquet"


def validation_predictions():
    dates = pd.DatetimeIndex(pd.read_parquet(PANEL, columns=["date"]).date.unique()).sort_values()
    end = dates[-1] + pd.Timedelta(days=1)
    bounds = [dates[dates.searchsorted(end-pd.DateOffset(years=k))] for k in range(5,0,-1)]
    p = pd.read_parquet(PANEL, filters=[("date","<",bounds[-1])])
    p["target_date"] = p.date.map(next_sessions(p.date))
    result = []
    for fold,(start,stop) in enumerate(zip(bounds,bounds[1:]),1):
        train = p[p.target_date < start]
        valid = p[(p.date >= start) & (p.target_date < stop)]
        assert train.groupby("date").vix.nunique().eq(1).all()
        threshold = train.drop_duplicates("date").vix.quantile(.75)
        known = train[train.excess_ret.notna()].copy()
        known["label"] = known.label.eq(1).astype(int)
        for name in ["logistique","lightgbm","momentum"]:
            if name == "momentum":
                pred = valid[["date","ticker","label","excess_ret","ret_20_rk"]].rename(columns={"ret_20_rk":"score"})
                pred = pred.sort_values(["date","score","ticker"],ascending=[True,False,True])
                pred["rank"] = pred.groupby("date").cumcount()+1
            else:
                cols = feature_columns("core")
                pred = ranking(fit(name,known,cols),valid,cols)
            pred = pred.merge(valid[["date","ticker","vix"]],on=["date","ticker"],validate="one_to_one")
            result.append(pred.assign(model=name,fold=fold,vix_threshold=threshold))
        print("Pli terminé",fold,flush=True)
    return pd.concat(result,ignore_index=True)


def classification_stats(p, level):
    # Les sommes des excès permettent la comparaison des rendements bruts :
    # la médiane commune au jour s'annule dans la différence.
    days = ["model","date"]
    groups = [*days,level]
    top = p[p["rank"]<=5].copy()
    top = top[top.groupby(days)[level].transform("count")==5]
    counts = top.groupby(groups).size().rename("concentration").reset_index()
    dominant = counts[counts.concentration==counts.groupby(days).concentration.transform("max")].copy()
    dominant = dominant.join(p.groupby(groups).size().rename("members"),on=groups)
    dominant = dominant.join(p.groupby(days).size().rename("universe"),on=days)
    dominant["weight"] = dominant.members/dominant.universe
    concentration = dominant.groupby(days).agg(concentration=("concentration","first"),
        weight=("weight","mean"),dominant_groups=(level," | ".join),n_tied=(level,"size"))
    concentration["tie"] = concentration.n_tied>1
    others = p[p["rank"]>5].groupby(groups).excess_ret.agg(["size","mean"])
    top = top.join(others,on=groups)
    top["diff"] = (top.excess_ret-top["mean"]).where(top["size"]>=2)
    d = concentration.join(top.groupby(days).agg(precision5=("hit","mean"),
                           diff_sum=("diff","sum"),peer_pairs=("diff","count"))).reset_index()
    filename = "sector_daily.csv" if level=="GICS Sector" else "subindustry_daily.csv"
    d.assign(peer_gap_bp=10000*d.diff_sum/d.peer_pairs.where(d.peer_pairs>0)).to_csv(OUT/filename,index=False)
    table = d.groupby(["model","concentration"]).agg(days=("date","size"),
        precision5=("precision5","mean"),universe_weight=("weight","mean"),
        diff_sum=("diff_sum","sum"),peer_pairs=("peer_pairs","sum"),tied_days=("tie","sum")).reset_index()
    table["frequency"] = table.days/table.groupby("model").days.transform("sum")
    table["peer_gap_bp"] = 10000*table.pop("diff_sum")/table.peer_pairs
    table["excluded_peer_pairs"] = 5*table.days-table.peer_pairs
    table["few_days"] = table.days<30
    return table.assign(level=level)


def analyze(p):
    keys = ["fold","date","model"]
    p["hit"] = p.label.eq(1)
    day = p.groupby(keys).agg(n=("ticker","size"),known=("excess_ret","count"),baseline=("hit","mean"),
                              vix=("vix","first"),threshold=("vix_threshold","first")).reset_index()
    good = day[(day.n>=5)&(day.known==day.n)].copy()
    precision = p[p["rank"]<=5].groupby(keys).hit.mean().rename("precision5")
    good = good.join(precision,on=keys)
    good["high_vix"] = good.vix >= good.threshold
    good.to_csv(OUT/"daily.csv",index=False)
    blocks = good.groupby(["fold","model"]).agg(start=("date","min"),end=("date","max"),
        days=("date","size"),precision5=("precision5","mean"),baseline=("baseline","mean")).reset_index()
    blocks.to_csv(OUT/"blocks.csv",index=False)
    regimes = good.groupby(["fold","threshold","high_vix","model"]).precision5.agg(["size","mean"])
    regimes.to_csv(OUT/"vix.csv")
    pairs = good.pivot(index=["fold","date"],columns="model",values="precision5").sort_index()
    assert pairs.notna().all().all()
    delta = 100*(pairs.lightgbm-pairs.logistique)
    delta.to_csv(OUT/"paired_daily_pp.csv",header=["delta_pp"])
    rng = np.random.default_rng(42)
    boots, points = [], []
    for fold,x in delta.groupby(level="fold"):
        a = x.to_numpy()
        # Blocs mobiles de 10 séances consécutives, jamais à cheval sur deux plis.
        starts = rng.integers(0,len(a)-9,(10000,(len(a)+9)//10))
        sampled = a[starts[:,:,None]+np.arange(10)].reshape(10000,-1)[:,:len(a)]
        means = sampled.mean(axis=1)
        boots.append(means)
        points.append((str(fold),len(a),a.mean(),*np.quantile(means,[.025,.975])))
    points.append(("moyenne plis",len(delta),delta.groupby(level="fold").mean().mean(),
                   *np.quantile(np.mean(boots,axis=0),[.025,.975])))
    intervals = pd.DataFrame(points,columns=["fold","days","delta_pp","low95","high95"])
    intervals.to_csv(OUT/"intervals.csv",index=False)
    mapping = pd.read_csv(OUT/"classification.csv")
    sector = p.merge(good[keys],on=keys,validate="many_to_one").merge(
        mapping,on="ticker",how="left",validate="many_to_one")
    for level in ["GICS Sector","GICS Sub-Industry"]:
        print(level,"tickers sans classification",sector.loc[sector[level].isna(),"ticker"].unique())
    groups = pd.concat([classification_stats(sector,level) for level in ["GICS Sector","GICS Sub-Industry"]])
    groups.to_csv(OUT/"sectors.csv",index=False)
    print(blocks.to_string(index=False),intervals.to_string(index=False),sep="\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse",action="store_true",help="Réutiliser les scores produits par ce protocole.")
    path = OUT/"validation_top_rest.parquet"
    if parser.parse_args().reuse:
        predictions = pd.read_parquet(path)
    else:
        predictions = validation_predictions()
        predictions.to_parquet(path,index=False)
    analyze(predictions)
