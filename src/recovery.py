import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DIR,
    WINDOWS
)
ASSETS = ('stock', 'market')


def load_data():
    context = pd.read_parquet(PROCESSED_DIR / 'volatility_context.parquet')
    dates = pd.DatetimeIndex(pd.to_datetime(context.index)).sort_values()
    if dates.empty or dates.has_duplicates or dates.hasnans:
        raise ValueError('Dates du contexte invalides')
    events = pd.read_parquet(PROCESSED_DIR / 'volatility_events.parquet')
    return events, dates


def validate_events(events, dates):
    required = {'asset', 'window', 'status', 'start_date', 'peak_date',
                'end_date', 'last_date', 'duration_sessions', 'return_threshold',
                'entry_vol', 'peak_vol', 'last_vol', 'max_drawdown'}
    if missing := required - set(events.columns):
        raise ValueError(f'Colonnes manquantes : {sorted(missing)}')
    e = events.copy()
    for c in ('start_date', 'peak_date', 'end_date', 'last_date'):
        e[c] = pd.to_datetime(e[c], errors='raise')
    if not e['asset'].isin(ASSETS).all() or not e['window'].isin(WINDOWS).all():
        raise ValueError('Actif ou fenetre inconnus')
    if not e['status'].isin(['open', 'closed']).all():
        raise ValueError('Statut inconnu')
    for _, g in e.sort_values('start_date').groupby(['asset', 'window']):
        previous = None
        for row in g.itertuples(index=False):
            if any(d not in dates for d in (row.start_date, row.peak_date, row.last_date)):
                raise ValueError('Date episode hors historique : relancer events.py')
            if not row.start_date <= row.peak_date <= row.last_date:
                raise ValueError('Dates episode incoherentes')
            duration = dates.get_loc(row.last_date) - dates.get_loc(row.start_date) + 1
            if duration != row.duration_sessions:
                raise ValueError('Duree incoherente')
            if previous is not None and row.start_date <= previous:
                raise ValueError('Episodes superposes')
            if row.status == 'closed':
                if row.end_date != row.last_date or not row.last_vol < row.return_threshold:
                    raise ValueError('Cloture incoherente')
            elif pd.notna(row.end_date) or row.last_date != dates[-1]:
                raise ValueError('Episode ouvert obsolete : relancer events.py')
            previous = row.last_date
    return e


def kaplan_meier(group):
    """Courbe P(duree > t), avec censure a droite pour les ouverts.

    Duree inclusive comme dans events.py. Les fins sont traitees avant
    les censures lorsqu'elles ont la meme duree observee.
    """
    columns = ['duration_sessions', 'at_risk', 'n_closed', 'n_censored', 'survival']
    if group.empty:
        return pd.DataFrame(columns=columns)
    at_risk = len(group)
    survival = 1.0
    rows = []
    for duration, g in group.groupby('duration_sessions', sort=True):
        closed = int(g['status'].eq('closed').sum())
        censored = int(g['status'].eq('open').sum())
        survival *= 1 - closed / at_risk
        rows.append(dict(duration_sessions=int(duration), at_risk=at_risk,
                         n_closed=closed, n_censored=censored, survival=survival))
        at_risk -= closed + censored
    return pd.DataFrame(rows, columns=columns)


def calculate_recovery(events, as_of):
    rows, curves = [], []
    for asset in ASSETS:
        for window in WINDOWS:
            group = events.loc[(events.asset == asset) & (events.window == window)]
            closed = group.loc[group.status == 'closed', 'duration_sessions'].astype(float)
            opened = group.loc[group.status == 'open']
            km = kaplan_meier(group)
            km_median = km.loc[km.survival <= 0.5, 'duration_sessions']
            quantile = lambda q: float(closed.quantile(q)) if len(closed) else np.nan
            rows.append(dict(date=pd.Timestamp(as_of), asset=asset, window=window,
                             n_events=len(group), n_closed=len(closed), n_open=len(opened),
                             min_duration=float(closed.min()), p25_duration=quantile(.25),
                             median_duration=quantile(.50), mean_duration=float(closed.mean()),
                             p75_duration=quantile(.75), p90_duration=quantile(.90),
                             max_duration=float(closed.max()),
                             km_median_duration=float(km_median.iloc[0]) if len(km_median) else np.nan))
            if not km.empty:
                curves.append(km.assign(date=pd.Timestamp(as_of), asset=asset, window=window))
    summary = pd.DataFrame(rows)
    distribution = events.loc[events.status == 'closed'].copy().reset_index(drop=True)
    opened = events.loc[events.status == 'open'].copy().reset_index(drop=True)
    km_columns = ['duration_sessions', 'at_risk', 'n_closed', 'n_censored', 'survival', 'date', 'asset', 'window']
    survival = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(columns=km_columns)
    return summary, distribution, opened, survival


def main():
    events, dates = load_data()
    events = validate_events(events, dates)
    summary, distribution, opened, survival = calculate_recovery(events, dates[-1])
    print('\n--- Recuperation historique (episodes termines) ---')
    print(summary.drop(columns='date').round(2).to_string(index=False))
    print('\n--- Episodes ouverts : duree observee, pas de duree finale ---')
    cols = ['asset', 'window', 'start_date', 'duration_sessions', 'last_vol', 'return_threshold']
    print(opened[cols].to_string(index=False) if len(opened) else 'Aucun episode ouvert.')
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, data in [('recovery_summary', summary), ('recovery_distribution', distribution),
                       ('recovery_open', opened), ('recovery_survival', survival)]:
        path = PROCESSED_DIR / f'{name}.parquet'
        data.to_parquet(path, index=False)
        print('Sauvegarde :', path)
    print('Etape 8 terminee.')
    return summary, distribution, opened, survival


if __name__ == '__main__':
    main()
