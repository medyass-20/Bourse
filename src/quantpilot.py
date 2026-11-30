"""Classement relatif après clôture, CPU. Dates de séance sans fuseau horaire."""
import json
from tempfile import TemporaryDirectory
from importlib.metadata import version
from pathlib import Path

import exchange_calendars as xc
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import build_labels, compute_features, feature_columns


def next_sessions(dates):
    days = pd.DatetimeIndex(pd.to_datetime(dates).unique()).sort_values()
    cal = xc.get_calendar('XNYS', start=days.min()-pd.Timedelta(days=10),
                          end=days.max()+pd.Timedelta(days=15))
    sessions = pd.DatetimeIndex(cal.sessions).tz_localize(None)
    if not days.isin(sessions).all():
        raise ValueError(f'Dates hors calendrier XNYS : {days.difference(sessions)}')
    return pd.Series(sessions[sessions.get_indexer(days)+1], index=days)


def keys(df):
    df = df.copy()
    df['date'] = pd.to_datetime(df.date, errors='raise')
    df['ticker'] = df.ticker.astype('string').str.strip()
    if (df[['date','ticker']].isna().any().any() or df.ticker.eq('').any()
            or df.duplicated(['date','ticker']).any()):
        raise ValueError('Date/ticker manquant, vide ou dupliqué')
    return df


def audit(panel, prices=None, market=None):
    print('Schéma fourni :', panel.dtypes.to_string())
    required = ['date','ticker','label','excess_ret', *feature_columns('core')]
    missing = sorted(set(required)-set(panel))
    if missing:
        raise ValueError(f'Renseigner le mapping colonne source → colonne attendue : {missing}. '
                         'excess_ret = rendement clôture à clôture J+1 moins médiane de la séance.')
    p = keys(panel)
    p['target_date'] = p.date.map(next_sessions(p.date))
    known = p.excess_ret.notna()
    middle = known & p.label.isna()
    counts = [len(p), int(p.label.notna().sum()), int(p.label.isna().sum())]
    print('Période', p.date.min(), p.date.max(), 'Effectifs total / avec / sans label', counts,
          'Écarts aux chiffres annoncés', np.subtract(counts,[263409,159164,104245]))
    print('Classes', p.label.value_counts(dropna=False).to_dict(),
          'Milieu connu', middle.sum(), 'Résultat inconnu', (~known).sum())
    print('Actions par séance', p.groupby('date').size().to_string())
    if (~np.isfinite(p.loc[known,'excess_ret'])).any():
        raise ValueError('Rendements infinis')
    numeric = [c for c in feature_columns('full') if c in p] + ['label','excess_ret']
    for col in numeric:
        if not pd.api.types.is_numeric_dtype(p[col]):
            raise ValueError(f'{col} doit être numérique. Vérifier son sens et son format dans le schéma.')
    if prices is not None:
        prices = keys(prices)
        future = next_sessions(prices.date)
        calendar = pd.Series(future.index.union(pd.DatetimeIndex(future.values)))
        expected = build_labels(prices, calendar)
        merged = p.merge(expected, on=['date','ticker'], how='left', indicator=True,
                         suffixes=('','_ref'), validate='one_to_one')
        if not merged['_merge'].eq('both').all():
            raise ValueError('Prix absents pour certaines clés du panel')
        for col in ['label','excess_ret']:
            np.testing.assert_allclose(merged[col], merged[col+'_ref'], equal_nan=True)
        print('Labels et rendements vérifiés sur les clôtures J et prochaine séance XNYS.')
    else:
        g = p.groupby('date').excess_ret
        high, low = g.transform('quantile', q=.70), g.transform('quantile', q=.30)
        expected = np.where(p.excess_ret>=high,1,np.where(p.excess_ret<=low,0,np.nan))
        if not np.allclose(expected,p.label,equal_nan=True):
            raise ValueError('Quantiles incompatibles avec le panel. Fournir prices.parquet '
                             'de l’univers initial pour contrôler les labels avant filtrage.')
        print('Quantiles vérifiés sur le panel. Alignement des rendements non confirmé sans clôtures.')
    if prices is not None and market is not None:
        market = market.copy()
        market['date'] = pd.to_datetime(market.date)
        day = sorted(p.date.unique())[p.date.nunique()//2]
        kind = 'full' if set(feature_columns('full')) <= set(p) else 'core'
        cols = feature_columns(kind)
        truncated = compute_features(prices[prices.date<=day],market[market.date<=day],kind)
        actual = p[p.date==day].set_index('ticker')[cols].sort_index()
        ref = truncated[truncated.date==day].set_index('ticker')[cols].sort_index()
        pd.testing.assert_frame_equal(actual, ref, check_dtype=False,check_index_type=False,
                                      check_exact=False,rtol=1e-7,atol=1e-9)
        print('Recalcul arrêté à',day,'validé.')
    else:
        print('Recalcul des indicateurs en attente des fichiers prices.parquet et market.parquet.')
    return p


def ranking(model, df, cols):
    out = df[[c for c in ['date','ticker','label','excess_ret'] if c in df]].copy()
    out['score'] = model.predict_proba(df[cols])[:,1]
    out = out.sort_values(['date','score','ticker'],ascending=[True,False,True])
    out['rank'] = out.groupby('date').cumcount()+1
    return out


def daily(pred):
    rows = []
    for day, g in pred.groupby('date'):
        g = g.sort_values('rank')
        # Exclusion de la séance entière : univers défini avant observation du résultat.
        valid = len(g)>=5 and g.excess_ret.notna().all()
        labeled = g.dropna(subset=['label'])
        auc = (roc_auc_score(labeled.label,labeled.score)
               if labeled.label.nunique()==2 else np.nan)
        rows.append((day,len(g),valid,g.head(5).label.eq(1).sum()/5 if valid else np.nan,
                     g.label.eq(1).mean() if valid else np.nan,auc))
    return pd.DataFrame(rows,columns=['date','universe','evaluated','precision5','baseline','auc'])


def fit(name, past, cols):
    labeled = past.dropna(subset=['label'])
    model = (make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                           LogisticRegression(max_iter=500))
             if name=='logistique' else LGBMClassifier(n_estimators=120,num_leaves=15,
                 learning_rate=.05,n_jobs=2,random_state=42,verbosity=-1))
    return model.fit(labeled[cols],labeled.label)


def experiment(p, out, compare24=False):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'Choisir un nouveau dossier pour cette expérience : {out}')
    dates = pd.DatetimeIndex(sorted(p.date.unique()))
    # Dernière année civile glissante pour le test, quatre années précédentes en validation.
    end = dates[-1]+pd.Timedelta(days=1)
    bounds = [dates[dates.searchsorted(end-pd.DateOffset(years=k))] for k in range(5,0,-1)]+[end]
    if bounds[0]<=dates[0] or len(set(bounds))<6:
        raise ValueError('Historique insuffisant pour quatre validations annuelles et un test annuel')
    configs = [(name,kind) for name in ['logistique','lightgbm']
               for kind in (['core','full'] if compare24 else ['core'])]
    if compare24 and not set(feature_columns('full'))<=set(p):
        raise ValueError('Comparaison à 24 demandée : fournir le panel full sur les mêmes lignes.')
    out.mkdir(parents=True)
    summaries, predictions = [], []
    best, best_scores = None, None
    decisions = []
    for name,kind in configs:
        cols = feature_columns(kind)
        scores = []
        for fold,(start,stop) in enumerate(zip(bounds[:4],bounds[1:5]),1):
            past = p[p.target_date<start]
            val = p[(p.date>=start)&(p.target_date<stop)]
            pred = ranking(fit(name,past,cols),val,cols)
            predictions.append(pred.assign(model=name,features=len(cols),fold=fold))
            m = daily(pred)
            if not m.evaluated.any():
                raise ValueError(f'Aucune séance évaluable au pli {fold}')
            scores.append(m.precision5.mean())
            summaries.append(dict(model=name,features=len(cols),fold=fold,
                train_start=past.date.min(),train_last_label=past.loc[past.label.notna(),'date'].max(),
                start=val.date.min(),end=val.date.max(),precision5=scores[-1],
                baseline=m.baseline.mean(),auc=m.auc.mean(),auc_days=m.auc.count(),
                evaluated=m.evaluated.sum(),days=len(m),coverage=m.evaluated.mean()))
        scores = np.array(scores)
        if best is None:
            best,best_scores = (name,kind),scores
            decisions.append(f'Référence initiale : {name} {kind}.')
        else:
            gain = (scores-best_scores).mean()
            wins = int((scores>best_scores).sum())
            replace = gain>.01 and wins>=3
            decisions.append(f'{name} {kind} contre {best[0]} {best[1]} : '
                             f'{100*gain:+.2f} points, mieux sur {wins}/4 plis, '
                             f'{"retenu" if replace else "candidat précédent conservé"}.')
            if replace:
                best,best_scores = (name,kind),scores
    table = pd.DataFrame(summaries)
    table.to_csv(out/'comparison.csv',index=False)
    pd.concat(predictions).to_parquet(out/'validation_predictions.parquet',index=False)
    name,kind = best
    cols = feature_columns(kind)
    past = p[p.target_date<bounds[-2]]
    model = fit(name,past,cols)
    test = p[p.date>=bounds[-2]]
    meta = dict(model=name,features=cols,train_end=str(past.loc[past.label.notna(),'date'].max()),
                test_start=str(test.date.min()),test_end=str(test.date.max()),
                decision='Ordre logistique puis LightGBM, core avant full pour chaque modèle. '
                'Remplacement si gain moyen > 1 point de Precision@5 et amélioration sur au moins 3 plis sur 4.',
                justification=decisions, validation_precision5=best_scores.tolist(),
                versions={k:version(k) for k in ['scikit-learn','lightgbm','pandas','numpy','joblib','exchange-calendars','pyarrow']})
    (out/'metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf8')
    joblib.dump(model,out/'model.joblib')
    pred = ranking(model,test,cols)
    pred.to_parquet(out/'test_predictions.parquet',index=False)
    metrics = daily(pred)
    metrics.to_csv(out/'test_daily.csv',index=False)
    print(table.to_string(index=False),meta,sep='\n')
    print('Test final', metrics[['precision5','baseline','auc']].mean().to_dict(),
          'séances évaluées',metrics.evaluated.sum(),'sur',len(metrics))
    return table


def classify(out, batch):
    out = Path(out)
    cols = json.loads((out/'metadata.json').read_text(encoding='utf8'))['features']
    missing = set(['date','ticker',*cols])-set(batch)
    if missing:
        raise ValueError(f'Colonnes à fournir : {sorted(missing)}')
    day = keys(batch[['date','ticker',*cols]])
    if day.date.nunique()!=1:
        raise ValueError('Fournir une seule séance')
    target = day.date.map(next_sessions(day.date)).iloc[0]
    return ranking(joblib.load(out/'model.joblib'),day,cols).assign(target_date=target)


def freeze_top_rest(panel_path, out):
    """Figement v2 sur l'échantillon pré-test du protocole validé."""
    import hashlib
    out = Path(out)
    if out.exists():
        if (out/'model.joblib').is_file() and (out/'metadata.json').is_file():
            return json.loads((out/'metadata.json').read_text(encoding='utf8'))
        raise ValueError(f'Dossier modèle incomplet : {out}')
    # Frontière originale fixe, même si le panel est enrichi ultérieurement.
    boundary = pd.Timestamp('2025-11-14')
    cols = feature_columns('core')
    p = keys(pd.read_parquet(panel_path, columns=['date','ticker','label','excess_ret',*cols],
                             filters=[('date','<',boundary)]))
    targets = p.date.map(next_sessions(p.date))
    train = p.loc[(targets<boundary) & p.excess_ret.notna()].copy()
    train['label'] = train.label.eq(1).astype(int)
    model = fit('logistique',train,cols)
    out.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'model'
        stage.mkdir()
        path = stage/'model.joblib'
        joblib.dump(model,path)
        meta = dict(model='logistique',target='top30_vs_rest',features=cols,
                    train_end=str(train.date.max().date()),n_train=len(train),
                    frozen_at=str(pd.Timestamp.now(tz='UTC')),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    versions={k:version(k) for k in ['scikit-learn','lightgbm','pandas','numpy','joblib','exchange-calendars','pyarrow']})
        (stage/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
        stage.rename(out)
    return meta


def paper_signal(out, batch):
    """Journal prospectif écrit une seule fois, entre clôture et ouverture XNYS."""
    out = Path(out)
    ranked = classify(out,batch)
    day, target = ranked.iloc[0][['date','target_date']]
    if len(ranked)<5:
        raise ValueError('Au moins cinq actions requises')
    input_day = keys(batch)
    if input_day['ret_20_rk'].isna().any():
        raise ValueError('Momentum manquant')
    momentum = input_day.sort_values(['ret_20_rk','ticker'],ascending=[False,True])
    ranked['momentum_rank'] = ranked.ticker.map(dict(zip(momentum.ticker,range(1,len(momentum)+1))))
    cal = xc.get_calendar('XNYS',start=day-pd.Timedelta(days=7),end=target+pd.Timedelta(days=7))
    now = pd.Timestamp.now(tz='UTC')
    if not cal.session_close(day)<=now<cal.session_open(target):
        return ranked, 'Simulation historique ou hors fenêtre de dépôt'
    folder = out/'paper'
    folder.mkdir(exist_ok=True)
    dest = folder/f'{day:%Y-%m-%d}.csv'
    if dest.exists():
        return pd.read_csv(dest), 'Signal déjà enregistré'
    ranked['issued_at'] = str(now)
    ranked['model_sha256'] = json.loads((out/'metadata.json').read_text())['sha256']
    ranked.to_csv(dest,index=False,mode='x')
    return ranked,'Signal prospectif enregistré'


def paper_results(out, prices, fee_bps):
    """Mesures par signal. Trade hebdomadaire égal-pondéré, ouverture à ouverture."""
    if not np.isfinite(fee_bps) or fee_bps<0:
        raise ValueError('Frais par transaction invalides')
    prices = keys(prices).set_index(['date','ticker'])
    rows = []
    for path in sorted((Path(out)/'paper').glob('*.csv')):
        s = pd.read_csv(path).set_index('ticker')
        day = pd.Timestamp(s.date.iloc[0])
        entry = pd.Timestamp(s.target_date.iloc[0])
        if entry not in prices.index.levels[0] or day not in prices.index.levels[0]:
            continue
        ret = prices.loc[entry,'close'].reindex(s.index)/prices.loc[day,'close'].reindex(s.index)-1
        if ret.isna().any():
            continue
        hit = ret>=ret.quantile(.70)
        # Dernière séance de la semaine du signal ; sortie à la première ouverture
        # suivant la semaine d'entrée, jours fériés inclus.
        weekly = day.to_period('W-FRI')!=entry.to_period('W-FRI')
        cal = xc.get_calendar('XNYS',start=day-pd.Timedelta(days=7),end=entry+pd.Timedelta(days=18))
        exit_day = cal.date_to_session(entry.to_period('W-FRI').end_time.normalize()+pd.Timedelta(days=1),direction='next')
        for name,col in [('logistique','rank'),('momentum','momentum_rank')]:
            top = s.nsmallest(5,col).index
            net = np.nan
            if weekly and exit_day in prices.index.levels[0]:
                gross = prices.loc[exit_day,'open'].reindex(top)/prices.loc[entry,'open'].reindex(top)
                if gross.notna().all():
                    fee = fee_bps/10000
                    net = gross.mean()*(1-fee)/(1+fee)-1
            rows.append(dict(signal=day,modele=name,precision5=hit.loc[top].mean(),
                             taux_reference=hit.mean(),rendement_hebdo_net=net))
    return pd.DataFrame(rows)
