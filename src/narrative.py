import numpy as np
import pandas as pd
from src.config import (
    PROCESSED_DIR,
    WINDOWS
)


LIMITS = (
    'Les volatilites annualisees sont historiques, pas des previsions. '
    'Les seuils P90/P75 et la fenetre choisie influencent les resultats. '
    'La regression sur le DAX mesure une association lineaire, pas une causalite ; '
    'le residu peut inclure des facteurs sectoriels ou omis. '
    'Les episodes et les fenetres glissantes ne sont pas independants. '
    'Les durees des episodes termines sont descriptives et peuvent etre biaisees '
    'par les episodes encore ouverts. Kaplan-Meier suppose une censure non informative. '
    'Aucune duree historique ne garantit un delai de retour futur.'
)


def number(value):
    try:
        v = float(value)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def fmt(value, spec, fallback='indisponible'):
    v = number(value)
    return format(v, spec) if v is not None else fallback


def read_optional(name, warnings):
    path = PROCESSED_DIR / f'{name}.parquet'
    if not path.exists():
        warnings.append(f'{name}.parquet absent')
        return pd.DataFrame()
    return pd.read_parquet(path)


def load_data():
    context = pd.read_parquet(PROCESSED_DIR / 'volatility_context.parquet')
    context.index = pd.to_datetime(context.index)
    context = context.sort_index()
    if context.empty or context.index.has_duplicates or context.index.hasnans:
        raise ValueError('Contexte vide ou dates invalides')
    date = context.index[-1]
    warnings = []
    model = read_optional('market_model', warnings)
    if not model.empty:
        model.index = pd.to_datetime(model.index)
        if not model.index.is_unique or model.index.max() != date:
            warnings.append('Modele de marche obsolete ou dates invalides')
            model = pd.DataFrame()
    summary = read_optional('recovery_summary', warnings)
    opened = read_optional('recovery_open', warnings)
    if summary.empty or 'date' not in summary or not pd.to_datetime(summary['date']).eq(date).all():
        warnings.append('Statistiques de recuperation non disponibles a cette date')
        summary = opened = pd.DataFrame()
    if not opened.empty and not pd.to_datetime(opened['last_date']).eq(date).all():
        warnings.append('Episodes ouverts obsoletes')
        opened = pd.DataFrame()
    return context, model, summary, opened, warnings


def describe_context(row, asset, n):
    prefix = f'{asset}_vol_{n}'
    v = number(row.get(prefix))
    p = number(row.get(prefix + '_percentile'))
    median = number(row.get(prefix + '_median'))
    ratio = number(row.get(prefix + '_ratio'))
    regime = row.get(prefix + '_regime')
    name = 'SMA Solar' if asset == 'stock' else 'DAX'
    if v is None:
        return f'{name} : volatilite indisponible.'
    text = f'{name} : volatilite annualisee de {v:.2%}'
    if p is not None:
        text += f', percentile historique {p:.2f}'
    if isinstance(regime, str) and regime:
        text += f' (regime {regime.lower()})'
    else:
        text += ' (regime indisponible)'
    if median is not None:
        text += f'. Mediane historique : {median:.2%}'
    if ratio is not None:
        text += f' ; ratio {ratio:.2f}x ({ratio-1:+.1%} par rapport a la mediane)'
    return text + '.'


def describe_risk(row, n):
    r2 = number(row.get(f'r2_{n}'))
    beta = number(row.get(f'beta_{n}'))
    alpha = number(row.get(f'alpha_{n}'))
    if r2 is None or not 0 <= r2 <= 1:
        return 'Decomposition du risque indisponible.'
    if r2 > .5:
        interpretation = 'La variance expliquee par le DAX est majoritaire.'
    elif r2 < .5:
        interpretation = 'La variance non expliquee par le DAX est majoritaire.'
    else:
        interpretation = 'Les deux composantes sont de meme importance.'
    return (f'DAX : {r2:.2%} de variance expliquee ; residu : {1-r2:.2%}. '
            f'Beta : {fmt(beta, ".2f")} ; alpha journalier : {fmt(alpha, ".4%")}. '
            + interpretation)


def describe_recovery(summary, opened, asset, n):
    if summary.empty:
        return 'Statistiques de recuperation indisponibles.'
    selected = summary.loc[(summary.asset == asset) & (summary.window == n)]
    if len(selected) != 1:
        return 'Statistiques de recuperation indisponibles.'
    row = selected.iloc[0]
    count = number(row.get('n_closed'))
    n_open = number(row.get('n_open'))
    if count is None or n_open is None:
        return 'Statistiques de recuperation indisponibles.'
    if count == 0:
        text = 'Aucun episode termine : duree mediane non estimable.'
    else:
        text = (f'{int(count)} episodes termines ; duree mediane historique : '
                f'{fmt(row.get("median_duration"), ".1f")} seances '
                f'(P25 : {fmt(row.get("p25_duration"), ".1f")} ; '
                f'P75 : {fmt(row.get("p75_duration"), ".1f")}).')
        if count < 10:
            text += ' Petit echantillon : prudence.'
    km = number(row.get('km_median_duration'))
    if km is not None:
        text += f' Mediane Kaplan-Meier (avec censure) : {km:.0f} seances.'
    else:
        text += ' Mediane Kaplan-Meier non atteinte ou indisponible.'
    if n_open == 0:
        text += ' Aucun episode ouvert.'
    else:
        current = opened.loc[(opened.asset == asset) & (opened.window == n)] if not opened.empty else opened
        if len(current) == 1:
            e = current.iloc[0]
            text += (f' Episode encore ouvert depuis le {pd.Timestamp(e.start_date):%d/%m/%Y} '
                     f'({int(e.duration_sessions)} seances observees), '
                     f'seuil de retour fixe : {fmt(e.return_threshold, ".2%")}. '
                     'La duree restante est inconnue.')
        else:
            text += f' {int(n_open)} episode(s) ouvert(s), details indisponibles.'
    return text


def generate_narrative(context, model, summary, opened):
    date = context.index[-1]
    row = context.iloc[-1]
    risk = model.loc[date] if not model.empty and date in model.index else pd.Series(dtype=float)
    rows = []
    for n in WINDOWS:
        a = describe_context(row, 'stock', n)
        b = describe_context(row, 'market', n)
        c = describe_risk(risk, n)
        d = describe_recovery(summary, opened, 'stock', n)
        e = describe_recovery(summary, opened, 'market', n)
        rows.append(dict(date=date, window=n, stock_context=a, market_context=b,
                         risk=c, stock_recovery=d, market_recovery=e,
                         summary=' '.join((a, b, c, 'SMA Solar : ' + d, 'DAX : ' + e)), limits=LIMITS))
    return pd.DataFrame(rows)


def main():
    context, model, summary, opened, warnings = load_data()
    result = generate_narrative(context, model, summary, opened)
    lines = [f'VOL CONTEXT - {context.index[-1]:%d/%m/%Y}']
    for row in result.itertuples(index=False):
        lines += [f'\n--- Horizon {row.window} seances ---', row.stock_context, row.market_context,
                  row.risk, 'SMA Solar : ' + row.stock_recovery, 'DAX : ' + row.market_recovery]
    lines += ['\n--- Limites ---', LIMITS]
    if warnings:
        lines += ['\n--- Avertissements ---', *warnings]
    text = '\n'.join(lines)
    print(text)
    result['warnings'] = '; '.join(warnings)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    result.to_parquet(PROCESSED_DIR / 'narrative.parquet', index=False)
    (PROCESSED_DIR / 'narrative.txt').write_text(text, encoding='utf-8')
    print('\nEtape 9 terminee.')
    return result


if __name__ == '__main__':
    main()
