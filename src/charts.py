from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from src.config import (
    PROCESSED_DIR,
    WINDOWS,CHARTS_DIR
)


NAMES = {'stock': 'SMA Solar', 'market': 'DAX'}
COLORS = {20: '#2563eb', 60: '#0d9488', 252: '#9333ea'}
STOCK, MARKET, RESIDUAL = '#2563eb', '#64748b', '#d97706'


def style(fig, title, ytitle=None, time_axis=False):
    fig.update_layout(title=title, template='plotly_white', height=500,
                      margin=dict(l=65, r=35, t=80, b=65),
                      legend=dict(orientation='h', y=-.2),
                      hovermode='x unified' if time_axis else 'closest',
                      font=dict(family='Arial, sans-serif', size=13))
    if ytitle:
        fig.update_yaxes(title_text=ytitle)
    if time_axis:
        fig.update_xaxes(title_text='Date', rangeselector=dict(buttons=[
            dict(count=1, label='1m', step='month', stepmode='backward'),
            dict(count=6, label='6m', step='month', stepmode='backward'),
            dict(count=1, label='1a', step='year', stepmode='backward'),
            dict(step='all', label='Tout')]))
    return fig


def price_chart(df, normalized=True):
    """Base 100 pour comparaison ; normalized=False pour les prix reels."""
    fig = go.Figure() if normalized else make_subplots(rows=2, cols=1, shared_xaxes=True,
                                                        subplot_titles=['SMA Solar (EUR, prix ajuste)', 'DAX (points)'])
    for i, asset in enumerate(('stock', 'market'), 1):
        price = df[f'{asset}_price']
        values = 100 * price / price.iloc[0] if normalized else price
        trace = go.Scatter(x=df.index, y=values, mode='lines', name=NAMES[asset],
                           line=dict(color=STOCK if asset == 'stock' else MARKET),
                           customdata=price.to_numpy(),
                           hovertemplate=('%{y:.2f} (base 100)<br>Prix ajuste : %{customdata:.2f}<extra>%{fullData.name}</extra>'
                                          if normalized else '%{y:.2f}<extra>%{fullData.name}</extra>'))
        if normalized:
            fig.add_trace(trace)
        else:
            fig.add_trace(trace, row=i, col=1)
    if normalized:
        fig.add_hline(y=100, line_dash='dot', line_color='#94a3b8')
    return style(fig, 'Evolution des prix' + (' — base 100' if normalized else ''),
                 'Indice base 100' if normalized else None, time_axis=True)


def volatility_chart(df, asset='stock'):
    fig = go.Figure()
    for n in WINDOWS:
        fig.add_trace(go.Scatter(x=df.index, y=df[f'{asset}_vol_{n}'], mode='lines',
                                 name=f'{n} seances', line=dict(color=COLORS[n]),
                                 connectgaps=False, hovertemplate='%{y:.2%}<extra>%{fullData.name}</extra>'))
    fig.update_yaxes(tickformat='.0%', rangemode='tozero')
    return style(fig, f'Volatilites annualisees — {NAMES[asset]}', 'Volatilite', True)


def cone_chart(cone, asset='stock'):
    d = cone.loc[cone.asset == asset].sort_values('window')
    x = d.window.astype(str).tolist()
    fig = go.Figure()
    for lower, upper, color, label in [('p05', 'p95', 'rgba(37,99,235,0.12)', 'P5–P95'),
                                       ('p25', 'p75', 'rgba(37,99,235,0.25)', 'P25–P75')]:
        fig.add_trace(go.Scatter(x=x, y=d[lower], mode='lines', line=dict(width=0),
                                 hoverinfo='skip', showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=d[upper], mode='lines', line=dict(width=0),
                                 fill='tonexty', fillcolor=color, name=label, hoverinfo='skip'))
    for c, name, color, dash in [('p50', 'Mediane historique', STOCK, 'solid'),
                                 ('p90', 'P90 historique', MARKET, 'dash'),
                                 ('current_vol', 'Volatilite actuelle', RESIDUAL, 'solid')]:
        fig.add_trace(go.Scatter(x=x, y=d[c], mode='lines+markers', name=name,
                                 line=dict(color=color, dash=dash, width=2.5),
                                 hovertemplate='%{y:.2%}<extra>%{fullData.name}</extra>'))
    fig.update_xaxes(title_text='Fenetre (seances)', type='category', categoryorder='array', categoryarray=x)
    fig.update_yaxes(tickformat='.0%', rangemode='tozero')
    return style(fig, f'Cone historique de volatilite — {NAMES[asset]}', 'Volatilite annualisee')


def risk_chart(model):
    """Part de variance expliquee vs residuelle, pas part de volatilite."""
    fig = go.Figure()
    latest = model.iloc[-1]
    x = [str(n) for n in WINDOWS]
    for name, prefix, color in [('Expliquee par le DAX', 'market_share', STOCK),
                                ('Non expliquee par le DAX', 'residual_share', RESIDUAL)]:
        values = [latest.get(f'{prefix}_{n}', np.nan) for n in WINDOWS]
        fig.add_trace(go.Bar(x=x, y=values, name=name, marker_color=color,
                             text=[f'{v:.1%}' if pd.notna(v) else '' for v in values],
                             textposition='inside', hovertemplate='%{y:.2%}<extra>%{fullData.name}</extra>'))
    fig.update_layout(barmode='stack')
    fig.update_xaxes(title_text='Fenetre (seances)', type='category')
    fig.update_yaxes(tickformat='.0%', range=[0, 1])
    return style(fig, f'Decomposition du risque SMA Solar — {model.index[-1]:%d/%m/%Y}', 'Part de variance')


def events_chart(df, events, asset='stock', window=20):
    if window not in WINDOWS:
        raise ValueError('Fenetre inconnue')
    vol = df[f'{asset}_vol_{window}']
    pct = df[f'{asset}_vol_{window}_percentile']
    subset = events.loc[(events.asset == asset) & (events.window == window)].sort_values('start_date')
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.72, .28], vertical_spacing=.09)
    fig.add_trace(go.Scatter(x=df.index, y=vol, mode='lines', name='Volatilite',
                             line=dict(color=STOCK), hovertemplate='%{y:.2%}<extra>Volatilite</extra>'), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=pct, mode='lines', name='Percentile historique',
                             line=dict(color=MARKET), hovertemplate='%{y:.2f}<extra>Percentile</extra>'), row=2, col=1)
    fig.add_hline(y=90, line_dash='dot', line_color='#dc2626', row=2, col=1)
    threshold_x, threshold_y = [], []
    for event in subset.itertuples(index=False):
        start, last = pd.Timestamp(event.start_date), pd.Timestamp(event.last_date)
        color = '#dc2626' if event.status == 'open' else '#d97706'
        fig.add_vrect(x0=start, x1=last, fillcolor=color, opacity=.12,
                      line_width=0, layer='below', row=1, col=1)
        threshold_x.extend([start, last, None])
        threshold_y.extend([event.return_threshold, event.return_threshold, None])
    if len(subset):
        fig.add_trace(go.Scatter(x=threshold_x, y=threshold_y, mode='lines', name='Seuil P75 memorise',
                                 line=dict(color='#0d9488', dash='dash'), connectgaps=False,
                                 hovertemplate='%{y:.2%}<extra>Seuil de retour</extra>'), row=1, col=1)
        for status, name, color in [('closed', 'Pic : episode termine', '#d97706'), ('open', 'Pic : episode ouvert', '#dc2626')]:
            g = subset.loc[subset.status == status]
            if g.empty:
                continue
            custom = [[pd.Timestamp(r.start_date).strftime('%d/%m/%Y'),
                       pd.Timestamp(r.last_date).strftime('%d/%m/%Y'), int(r.duration_sessions)] for r in g.itertuples()]
            fig.add_trace(go.Scatter(x=g.peak_date, y=g.peak_vol, mode='markers', name=name,
                                     marker=dict(color=color, size=8, symbol='diamond'), customdata=custom,
                                     hovertemplate='Pic : %{y:.2%}<br>Debut : %{customdata[0]}<br>Derniere date : %{customdata[1]}<br>Duree observee : %{customdata[2]} seances<extra>%{fullData.name}</extra>'), row=1, col=1)
    else:
        fig.add_annotation(text='Aucun episode detecte', xref='paper', yref='paper', x=.5, y=.98, showarrow=False)
    fig.update_yaxes(title_text='Volatilite', tickformat='.0%', row=1, col=1)
    fig.update_yaxes(title_text='Percentile', range=[0, 100], row=2, col=1)
    style(fig, f'Episodes de volatilite — {NAMES[asset]} ({window} seances)')
    fig.update_layout(height=650, hovermode='closest')
    fig.update_xaxes(title_text='Date', row=2, col=1)
    return fig


def load_data():
    context = pd.read_parquet(PROCESSED_DIR / 'volatility_context.parquet')
    model = pd.read_parquet(PROCESSED_DIR / 'market_model.parquet')
    cone = pd.read_parquet(PROCESSED_DIR / 'volatility_cone.parquet')
    events = pd.read_parquet(PROCESSED_DIR / 'volatility_events.parquet')
    for frame in (context, model):
        frame.index = pd.to_datetime(frame.index)
        frame.sort_index(inplace=True)
        if frame.empty or frame.index.has_duplicates or frame.index.hasnans:
            raise ValueError('Dates invalides')
    if not model.index.equals(context.index):
        raise ValueError('Modele de marche obsolete ou dates differentes')
    if len(cone) != 6 or not pd.to_datetime(cone['date']).eq(context.index[-1]).all():
        raise ValueError('Cone de volatilite obsolete')
    for col in ('start_date', 'peak_date', 'end_date', 'last_date'):
        events[col] = pd.to_datetime(events[col])
    if not events.empty:
        if not events['last_date'].isin(context.index).all() or not events.loc[events.status == 'open', 'last_date'].eq(context.index[-1]).all():
            raise ValueError('Episodes obsoletes ou dates invalides')
    return context, model, cone, events


def build_charts(context, model, cone, events):
    return {'01_prices': price_chart(context),
            '02_volatility': volatility_chart(context),
            '03_cone': cone_chart(cone),
            '04_market_risk': risk_chart(model),
            '05_events': events_chart(context, events)}


def main():
    context, model, cone, events = load_data()
    figures = build_charts(context, model, cone, events)
    # Variantes facultatives, utiles pour comparer le titre et le marche.
    figures['01_prices_actual'] = price_chart(context, normalized=False)
    figures['02_volatility_dax'] = volatility_chart(context, 'market')
    figures['03_cone_dax'] = cone_chart(cone, 'market')
    for asset in ('stock', 'market'):
        for n in WINDOWS:
            if (asset, n) != ('stock', 20):
                figures[f'05_events_{asset}_{n}'] = events_chart(context, events, asset, n)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        path = CHARTS_DIR / f'{name}.html'
        fig.write_html(str(path), include_plotlyjs='directory', full_html=True)
        print('Graphique :', path)
    print('Etape 10 terminee. Ouvrir les fichiers HTML dans le navigateur.')
    return figures


if __name__ == '__main__':
    main()
