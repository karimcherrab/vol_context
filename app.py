import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import PROCESSED_DIR, WINDOWS

from src.volatility import calculate_volatility_cone
from src.events import build_events
from src.recovery import calculate_recovery
from src.ai_luna import show_ai_note
from src.charts import (
    price_chart,
    volatility_chart,
    cone_chart,
    risk_chart,
    events_chart
)

DATA = PROCESSED_DIR


ASSETS = {'SMA Solar (S92.DE)': 'stock', 'DAX (^GDAXI)': 'market'}
PERIODS = {'3 mois': 3, '6 mois': 6, '1 an': 12, '3 ans': 36, '5 ans': 60, 'Tout l’historique': None}


def load_inputs():
    frames = []
    for name in ('volatility_context', 'market_model'):
        path = DATA / f'{name}.parquet'
        if not path.is_file():
            raise FileNotFoundError(f'Fichier absent : {path}')
        frame = pd.read_parquet(path)
        frame.index = pd.to_datetime(frame.index)
        frame = frame.sort_index()
        if frame.empty or frame.index.has_duplicates or frame.index.hasnans:
            raise ValueError(f'Dates invalides : {name}')
        frames.append(frame)
    context, model = frames
    required = {'stock_price', 'market_price'}
    for asset in ASSETS.values():
        for n in WINDOWS:
            col = f'{asset}_vol_{n}'
            required.update([col, col+'_median', col+'_percentile', col+'_ratio', col+'_regime'])
    if missing := required - set(context.columns):
        raise ValueError(f'Colonnes de contexte absentes : {sorted(missing)}')
    required_model = {f'{c}_{n}' for n in WINDOWS for c in ('alpha','beta','r2','market_share','residual_share')}
    if missing := required_model - set(model.columns):
        raise ValueError(f'Colonnes du modele absentes : {sorted(missing)}')
    if not context.index.equals(model.index):
        raise ValueError('Dates du contexte et du modele différentes : relancer les étapes 4 à 6.')
    for c in ('stock_price','market_price','stock_return','market_return'):
        if c in context and c in model and not np.allclose(context[c], model[c], equal_nan=True, rtol=1e-10, atol=1e-12):
            raise ValueError(f'Fichiers incohérents ({c}) : relancer les étapes 4 à 6.')
    return context, model


def snapshot(context, model, date):
    """Recalculer les objets dépendant de la date, sans données postérieures."""
    date = pd.Timestamp(date)
    if date not in context.index:
        raise ValueError('La date doit correspondre à une séance disponible.')
    history = context.loc[:date].copy()
    risk = model.loc[:date].copy()
    cone = calculate_volatility_cone(history, as_of=date)
    events = build_events(history)
    summary, distribution, opened, survival = calculate_recovery(events, date)
    return history, risk, cone, events, summary, distribution, opened, survival


def display_slice(history, period):
    months = PERIODS[period]
    return history if months is None else history.loc[history.index[-1]-pd.DateOffset(months=months):]


def select_group(frame, asset, window):
    return frame.loc[(frame['asset'] == asset) & (frame['window'] == window)].copy()


def format_value(value, spec='.2f', suffix=''):
    try:
        value = float(value)
        return f'{value:{spec}}{suffix}' if np.isfinite(value) else 'N/D'
    except (TypeError, ValueError):
        return 'N/D'


def recovery_chart(closed, survival):
    fig = go.Figure()
    if len(closed):
        fig.add_trace(go.Histogram(x=closed.duration_sessions, name='Épisodes terminés', marker_color='#2563eb'))
    else:
        fig.add_annotation(text='Aucun épisode terminé', x=.5, y=.5, xref='paper', yref='paper', showarrow=False)
    fig.update_layout(title='Distribution des durées terminées', xaxis_title='Séances (inclusives)', yaxis_title='Nombre d’épisodes', template='plotly_white', height=360, margin=dict(t=55,b=45,l=50,r=20))
    km = go.Figure()
    if len(survival):
        s = survival.sort_values('duration_sessions')
        km.add_trace(go.Scatter(x=[0]+s.duration_sessions.tolist(), y=[1.0]+s.survival.tolist(), mode='lines+markers', line_shape='hv', name='Kaplan–Meier', line=dict(color='#0d9488'), hovertemplate='%{x} séances · %{y:.1%}<extra></extra>'))
        km.add_hline(y=.5,line_dash='dot',line_color='#64748b')
    else:
        km.add_annotation(text='Aucun épisode observé', x=.5, y=.5, xref='paper', yref='paper', showarrow=False)
    km.update_layout(title='Probabilité estimée de rester en épisode', xaxis_title='Séances', yaxis_title='Survie estimée', template='plotly_white', height=360, margin=dict(t=55,b=45,l=50,r=20))
    km.update_yaxes(tickformat='.0%', range=[0,1.05])
    return fig, km


def episode_table(events):
    cols = {'start_date':'Début','peak_date':'Pic','end_date':'Fin','last_date':'Dernière observation','status':'Statut','duration_sessions':'Durée (séances)','entry_vol':'Vol. initiale','peak_vol':'Vol. maximale','last_vol':'Dernière vol.','return_threshold':'Seuil de retour','max_drawdown':'Drawdown prix','vol_drawdown':'Repli depuis le pic'}
    result = events.sort_values('start_date', ascending=False)[list(cols)].copy().rename(columns=cols)
    result['Statut'] = result['Statut'].map({'open':'Ouvert','closed':'Terminé'})
    for c in ('Début','Pic','Fin','Dernière observation'):
        result[c] = pd.to_datetime(result[c]).dt.strftime('%d/%m/%Y').fillna('—')
    for c in ('Vol. initiale','Vol. maximale','Dernière vol.','Seuil de retour','Drawdown prix','Repli depuis le pic'):
        result[c] = result[c].map(lambda v: format_value(v,'.2%'))
    return result


def main():
    import streamlit as st
    st.set_page_config(page_title='Vol Context', page_icon='📈', layout='wide', initial_sidebar_state='expanded')
    st.markdown('''<style>
      .block-container {max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem;}
      [data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: 14px;}
      [data-testid="stMetricLabel"] {font-size: .85rem;}
    </style>''', unsafe_allow_html=True)
    st.title('Vol Context')
    st.caption('ANALYSE HISTORIQUE DE LA VOLATILITÉ  /  SMA Solar & DAX  /  Données journalières')
    try:
        context, model = load_inputs()
    except Exception as exc:
        st.error(f'Impossible de charger les données : {exc}')
        st.info('Exécuter data.py, volatility.py puis market_model.py avant de lancer le dashboard.')
        st.stop()
    with st.sidebar:
        st.header('Filtres')
        asset_label = st.selectbox('Titre / actif analysé', list(ASSETS))
        asset = ASSETS[asset_label]
        window = st.selectbox('Horizon de volatilité', WINDOWS, format_func=lambda n: f'{n} séances')
        selected_date = st.date_input('Date d’analyse', value=context.index[-1].date(), min_value=context.index[0].date(), max_value=context.index[-1].date())
        date = context.index[context.index.searchsorted(pd.Timestamp(selected_date), side='right')-1]
        if date.date() != selected_date:
            st.caption(f'Hors séance : analyse au {date:%d/%m/%Y}.')
        period = st.selectbox('Période affichée', list(PERIODS), index=2)
        normalized = st.checkbox('Prix en base 100', value=True)
        st.divider()
        st.caption(f'Historique disponible : {context.index[0]:%d/%m/%Y} – {context.index[-1]:%d/%m/%Y}')
        st.caption('La période filtre les graphiques et le tableau, pas les statistiques historiques.')
        st.caption('Le DAX est le seul indice de référence de ce modèle.')
    # Cache Streamlit : les DataFrames et la date font partie de la clé.
    get_snapshot = st.cache_data(show_spinner=False)(snapshot)
    try:
        history, risk, cone, events, summary, distribution, opened, survival = get_snapshot(context, model, date)
    except Exception as exc:
        st.error(f'Calcul impossible : {exc}')
        st.stop()
    visible = display_slice(history, period)
    row = history.iloc[-1]
    r = risk.iloc[-1]
    col = f'{asset}_vol_{window}'
    stats = select_group(summary, asset, window).iloc[0]
    selected_events = select_group(events, asset, window)
    visible_events = selected_events.loc[selected_events.last_date >= visible.index[0]]
    closed = select_group(distribution, asset, window)
    km = select_group(survival, asset, window)
    current_event = select_group(opened, asset, window)
    st.subheader(f'{asset_label} · {date:%d/%m/%Y} · {window} séances')
    k = st.columns(4)
    k[0].metric('Volatilité annualisée', format_value(row.get(col),'.2%'))
    k[1].metric('Percentile historique', format_value(row.get(col+'_percentile'),'.2f',' / 100'))
    regime = row.get(col+'_regime')
    k[2].metric('Régime historique', regime if isinstance(regime,str) else 'N/D')
    k[3].metric('Ratio sur médiane', format_value(row.get(col+'_ratio'),'.2f',' ×'))
    k = st.columns(4)
    k[0].metric('Médiane historique', format_value(row.get(col+'_median'),'.2%'))
    k[1].metric('Bêta SMA / DAX', format_value(r.get(f'beta_{window}')))
    k[2].metric('Variance SMA expliquée', format_value(r.get(f'r2_{window}'),'.2%'))
    k[3].metric('Récupération médiane', format_value(stats.median_duration,'.1f',' j'))
    st.caption('Le bêta et le R² concernent toujours SMA Solar par rapport au DAX. Durée de récupération en séances boursières.')

    show_ai_note(
        history,
        r,
        stats,
        current_event,
        cone
    )
    st.markdown('### 01 · Prix et contexte historique')
    st.plotly_chart(price_chart(visible, normalized=normalized), use_container_width=True, key='prices')
    a,b = st.columns(2)
    with a:
        st.plotly_chart(volatility_chart(visible, asset), use_container_width=True, key='volatility')
    with b:
        st.plotly_chart(cone_chart(cone, asset), use_container_width=True, key='cone')
    st.caption('Cône historique calculé avec les observations antérieures à la date sélectionnée ; ce n’est pas un intervalle de prévision.')
    st.markdown('### 02 · Décomposition du risque de SMA Solar')
    st.plotly_chart(risk_chart(risk), use_container_width=True, key='risk')
    a,b,c = st.columns(3)
    a.metric('Alpha journalier', format_value(r.get(f'alpha_{window}'),'.4%'))
    b.metric('Part expliquée par le DAX', format_value(r.get(f'market_share_{window}'),'.2%'))
    c.metric('Part non expliquée', format_value(r.get(f'residual_share_{window}'),'.2%'))
    st.caption('Les proportions portent sur la variance, non sur la volatilité. Le résidu peut inclure des facteurs sectoriels ou omis.')
    st.markdown('### 03 · Épisodes et récupération')
    a,b,c,d = st.columns(4)
    a.metric('Épisodes terminés', int(stats.n_closed))
    b.metric('Épisodes ouverts', int(stats.n_open))
    c.metric('Durée médiane (terminés)', format_value(stats.median_duration,'.1f',' j'))
    d.metric('Médiane Kaplan–Meier', format_value(stats.km_median_duration,'.0f',' j'))
    # Les épisodes qui chevauchent la période restent complets dans le tableau.
    fig = events_chart(visible, visible_events, asset, window)
    fig.update_xaxes(range=[visible.index[0], visible.index[-1]] if len(visible)>1 else None)
    st.plotly_chart(fig, use_container_width=True, key='events')
    h,s = recovery_chart(closed, km)
    a,b = st.columns(2)
    with a: st.plotly_chart(h, use_container_width=True, key='durations')
    with b: st.plotly_chart(s, use_container_width=True, key='survival')
    st.caption('Les statistiques de récupération utilisent tout l’historique disponible à la date choisie. Les épisodes ouverts sont censurés à droite ; aucune durée restante n’est garantie.')
    st.markdown('#### Tableau des épisodes historiques')
    status = st.radio('Afficher', ['Tous','Terminés','Ouverts'], horizontal=True)
    table = visible_events if status=='Tous' else visible_events.loc[visible_events.status == ('closed' if status=='Terminés' else 'open')]
    st.caption('Épisodes chevauchant la période affichée, avec leurs durées complètes observées à la date d’analyse.')
    if table.empty:
        st.info('Aucun épisode correspondant aux filtres.')
    else:
        st.dataframe(episode_table(table), hide_index=True, use_container_width=True)
        st.download_button('Exporter les épisodes (CSV)', table.to_csv(index=False).encode('utf-8-sig'), file_name=f'episodes_{asset}_{window}_{date:%Y%m%d}.csv', mime='text/csv')
    with st.expander('Méthodologie et limites'):
        st.write(
            "Les volatilités annualisées sont historiques, pas des prévisions. "
            "La régression sur le DAX mesure une association linéaire, pas une causalité. "
            "Les durées des épisodes terminés peuvent être biaisées par les épisodes encore ouverts. "
            "Kaplan–Meier suppose une censure non informative. "
            "Aucune durée historique ne garantit un délai de retour futur."
        )
        st.write('P90 à l’entrée, retour strictement sous le P75 mémorisé à l’ouverture. Minimum de 252 observations passées pour le contexte. Les prix ajustés fournis peuvent avoir été révisés rétroactivement par le fournisseur ; l’absence de données futures dans les calculs ne garantit pas des données source point-in-time.')
        st.write('La durée inclut la séance de début et la séance de fin. Les fenêtres glissantes sont dépendantes. Le dashboard est descriptif et ne constitue pas un signal de trading.')
    st.caption('Vol Context · Analyse reproductible · Sources : fichiers Parquet locaux issus de Yahoo Finance.')


if __name__ == '__main__':
    main()
