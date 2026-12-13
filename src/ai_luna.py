"""Note d'analyse de Vol Context, affichée dans la page Streamlit.

Appel existant dans app.py : show_ai_note(history, risk, stats, events, cone).
Le serveur n'envoie que le JSON visible et les consignes, sur clic explicite.
"""

import json
import os
import re
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]
ENV_FILE = BASE_DIR / ".env"
MODEL = "gpt-6-luna"
EFFORT = "medium"
MAX_OUTPUT_TOKENS = 6000

PROMPT = """
Tu es analyste des risques dans une équipe de gestion actions. Tu rédiges
la note de Vol Context pour le gérant qui prépare sa revue de portefeuille.
Il voit déjà les graphiques. Donne-lui une conclusion chiffrée, ce qui la
nuance et les observations qui permettraient de la confirmer ou de la réviser.

LECTURE DES DONNÉES

Utilise exclusivement le JSON fourni, à la date indiquée. Centre la note sur
actif et horizon_seances. Distingue la fenêtre de calcul de la volatilité
annualisée et le nombre de séances écoulées depuis chaque relevé.

Dans vol_recente_horizon_choisi, lis SMA_pct pour SMA Solar et DAX_pct pour
le DAX. Pour chaque série, V(k) désigne la valeur dont J_moins vaut k.
Calcule D1, D5 et D20 avec Dk = V(0) − V(k), en points de pourcentage.
Un écart négatif indique une baisse. N’interpole aucune séance manquante.

Pour l’actif choisi, vérifie si le mouvement se concentre sur la dernière
séance. Écarte tout ratio si D1 ou D5 manque, si D5 est nul, minime au
regard des fluctuations récentes ou trop sensible aux arrondis.
Si D1 et D5 ont le même signe et si 0,5 < D1 / D5 ≤ 1, calcule 100 × D1 / D5.
Arrondis à l’entier et précise dans la synthèse la part de la dernière
séance dans le recul net ou la hausse nette sur cinq séances. En cas de
retournement ou de compensation, privilégie les écarts en points.
Ce pourcentage décrit la répartition du mouvement dans le temps. Il ne
mesure jamais la contribution du rendement sortant.

CONTENU DE LA NOTE

synthese — 40 mots. En deux ou trois phrases autonomes, indique l’actif,
l’horizon, le taux de volatilité actuel et son caractère habituel ou rare.
Mets en avant le fait qui change le plus le diagnostic et précise ce qui
reste à confirmer. Si le ratio précédent est pertinent, cite-le une seule fois.

diagnostic — 30 mots. Compare le niveau à sa médiane. Cite le rang sur 100
et respecte le régime fourni. Nuance un franchissement marginal. Relie les
fenêtres de 20, 60 et 252 séances en une phrase. Un niveau fréquent pour
un titre peut rester élevé en valeur absolue.

dynamique — 40 mots. Chiffre les variations sur une, cinq et vingt séances.
Utilise les relevés intermédiaires pour distinguer repli progressif, rupture
et rebond. Si le remplacement du rendement sortant par le rendement entrant
éclaire le mouvement, cite les deux en % et explique l’effet de fenêtre
possible. Ne le quantifie pas. Une séance ne suffit pas à établir une tendance.

marche — 40 mots. Compare les niveaux et les régimes de SMA Solar et du DAX
sur la même fenêtre. Signale des trajectoires opposées depuis J-20 uniquement
si elles sont observées. Même si le DAX est sélectionné, le bêta mesure la
sensibilité des rendements de SMA au DAX. Interprète le R² et la part de
variance inexpliquée par ce modèle. N’attribue aucune cause au solde.
Une seule estimation ne renseigne pas sur l’évolution du bêta ou du R².

historique — 20 mots. Pour l’actif et l’horizon choisis, indique le nombre
d’épisodes terminés, leur médiane en séances et le statut episode_ouvert.
Sans épisode terminé, la médiane est indisponible. Si un épisode est ouvert,
ajoute son début, sa durée observée et son seuil fixe de sortie. Le régime
courant ne suffit pas à déterminer ce statut. Ne prédis aucune durée restante.

vigilance — 50 mots au total. Classe exactement trois contrôles distincts
par priorité. Chaque titre de deux à cinq mots nomme l’enjeu. Chaque action
commence par un infinitif et précise le signal observable à la prochaine revue.
Évite les formules vagues comme « surveiller l’évolution du risque ».

• Épisode ouvert. Priorité au passage strictement sous sortie_si_vol_sous_pct,
  fixé à l’entrée. Ne lui substitue jamais le P75 courant.
• Aucun épisode ouvert. Regroupe P75 et P90 dans un seul contrôle avec leurs
  valeurs disponibles. Ces repères évoluent avec l’historique. Un rang d’au
  moins 90 déclenche l’entrée dans un épisode.
• Pour les deux autres contrôles, choisis deux enjeux différents étayés par
  les données, par exemple la persistance du repli après la sortie d’un
  rendement extrême, la divergence avec le marché ou le contraste entre horizons.

RÉDACTION ET CONTRÔLE

Renvoie uniquement l’objet JSON conforme au schéma demandé. Vise 220 mots,
entre 200 et 250 au total, titres des contrôles inclus. Les budgets par
rubrique sont indicatifs. Si les données sont insuffisantes, reste plus bref.

Écris en français naturel, avec des phrases courtes, des virgules décimales
et deux décimales au plus. Dans les valeurs, évite titres de section,
numérotation, points-virgules, Markdown et commentaires sur les consignes.
L’interface rappelle les limites générales. Mentionne uniquement les réserves
qui changent la lecture du cas présent. Chaque rubrique apporte un fait nouveau.

Une valeur null est indisponible. Ne la remplace pas par zéro. N’invente
aucun chiffre, événement ou lien causal. Aucune prévision de prix, consigne
de transaction ou recommandation d’allocation. Avant de rendre la note,
vérifie signes, unités, horizons et cohérence des chiffres. Élimine les
répétitions et raccourcis le texte s’il dépasse 250 mots.
""".strip()

DETAILS = {
    "diagnostic": "Diagnostic général",
    "dynamique": "Dynamique récente",
    "marche": "Risque de marché",
    "historique": "Perspective historique",
}

# L'API sépare les rubriques avant affichage. Les sauts de ligne de la réponse
# et le choix des mots du modèle ne déterminent jamais la mise en page.
PARAGRAPHS = ("synthese", *DETAILS)
FORMAT = {
    "type": "json_schema",
    "name": "note_volatilite",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": [*PARAGRAPHS, "vigilance"],
        "properties": {
            **{name: {"type": "string"} for name in PARAGRAPHS},
            "vigilance": {
                "type": "array",
                "minItems": 3,
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "properties": {"titre": {"type": "string"}, "action": {"type": "string"}},
                    "required": ["titre", "action"],
                    "additionalProperties": False,
                },
            },
        },
    },
}


# ---------------- 1. Préparation des données du tableau de bord ----------------


def num(value, scale=1):
    if pd.isna(value):
        return None
    return round(float(value) * scale, 2)


def build_payload(history, risk, stats, events, cone):
    date = pd.Timestamp(stats["date"])

    # Exclure les données futures
    h = history.loc[:date]
    row = h.loc[date]
    if isinstance(risk, pd.DataFrame):
        r = risk.loc[date]
    else:
        r = risk
    asset = stats["asset"]
    window = int(stats["window"])
    names = {"stock": "SMA Solar", "market": "DAX"}

    # A. Volatilités et contexte historique
    levels = {}
    for key, name in names.items():
        levels[name] = {}
        for w in (20, 60, 252):
            col = f"{key}_vol_{w}"
            regime = row[col + "_regime"]
            levels[name][str(w)] = {
                "vol_pct": num(row[col], 100),
                "mediane_pct": num(row[col + "_median"], 100),
                "rang_sur_100": num(row[col + "_percentile"]),
                "regime": (None if pd.isna(regime) else str(regime)),
                "ratio": num(row[col + "_ratio"]),
            }

    # B. Évolution récente de la volatilité
    recent = []
    for j in [20, *range(9, -1, -1)]:
        if j < len(h):
            previous = h.iloc[-1 - j]
            recent.append(
                {
                    "J_moins": j,
                    "date": str(previous.name.date()),
                    "SMA_pct": num(previous[f"stock_vol_{window}"], 100),
                    "DAX_pct": num(previous[f"market_vol_{window}"], 100),
                }
            )

    # C. Sélection des données pertinentes
    def selected(df):
        return df[(df["asset"] == asset) & (df["window"] == window)]

    q = selected(cone).iloc[0]
    group = selected(events)
    opened = group[group["status"] == "open"]

    # D. Épisode actuellement ouvert
    episode = None
    if not opened.empty:
        e = opened.iloc[0]
        episode = {
            "debut": str(e.start_date.date()),
            "seances_observees": int(e.duration_sessions),
            "sortie_si_vol_sous_pct": num(e.return_threshold, 100),
        }

    # E. Rendement sortant de la fenêtre
    old = h.iloc[-1 - window] if len(h) > window + 1 else None

    # F. Construction du dictionnaire final
    return {
        "actif": names[asset],
        "date": str(date.date()),
        "debut_historique": str(h.index[0].date()),
        "horizon_seances": window,
        "volatilites_annualisees": levels,
        "vol_recente_horizon_choisi": recent,
        "rendements_log_actif": {
            "entrant_pct": num(row[f"{asset}_return"], 100),
            "sortant_pct": (num(old[f"{asset}_return"], 100) if old is not None else None),
        },
        "SMA_par_rapport_au_DAX": {
            "beta": num(r[f"beta_{window}"]),
            "variance_expliquee_pct": num(r[f"r2_{window}"], 100),
            "variance_residuelle_pct": num(r[f"residual_share_{window}"], 100),
        },
        "actif_horizon_choisi": {
            "observations_passees": int(q.n_history),
            "P75_pct": num(q.p75, 100),
            "P90_pct": num(q.p90, 100),
            "episodes_termines": int(stats.n_closed),
            "duree_mediane_seances": num(stats.median_duration),
            "episode_ouvert": not opened.empty,
            "details_si_ouvert": episode,
        },
    }


# ---------------- 2. Appel unique à l'API sur action de l'utilisateur ----------------


def _api_key():
    """Lire la clé uniquement côté serveur. Ne jamais l'inclure dans les données."""
    from dotenv import dotenv_values

    if not ENV_FILE.exists() and not os.getenv("OPENAI_API_KEY"):
        try:
            with ENV_FILE.open("x", encoding="utf-8") as file:
                file.write("OPENAI_API_KEY=\n")
        except FileExistsError:
            pass  # Une autre session vient de créer le fichier.
    config = dotenv_values(ENV_FILE, encoding="utf-8-sig") if ENV_FILE.is_file() else {}
    return (config.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()


class NoteError(Exception):
    """Message destiné au gérant, sans donnée de connexion."""


def _parse_response(response):
    if response.status != "completed":
        reason = getattr(response.incomplete_details, "reason", None)
        if reason == "max_output_tokens":
            raise NoteError(
                "La limite de génération a été atteinte. Réduisez EFFORT ou augmentez MAX_OUTPUT_TOKENS."
            )
        if reason == "content_filter":
            raise NoteError("Un filtre de contenu a interrompu la rédaction.")
        raise NoteError("La génération n’a pas abouti. Le diagnostic local reste disponible.")

    if not response.output_text:
        raise NoteError("Le modèle n’a renvoyé aucune note exploitable.")
    try:
        note = json.loads(response.output_text)
        texts = [note[field] for field in PARAGRAPHS]
        points = note["vigilance"]
        if not isinstance(points, list) or len(points) != 3:
            raise ValueError
        texts.extend(point[key] for point in points for key in ("titre", "action"))
        if any(not isinstance(value, str) or not value.strip() for value in texts):
            raise ValueError
    except (ValueError, KeyError, TypeError) as exc:
        raise NoteError("La note reçue ne contient pas toutes les rubriques attendues.") from exc
    return note


def generate_note(payload, key):
    from openai import OpenAI, OpenAIError

    try:
        with OpenAI(
            api_key=key, timeout=120, max_retries=0, base_url="https://api.openai.com/v1"
        ) as client:
            response = client.responses.create(
                model=MODEL,
                instructions=PROMPT,
                input=payload,
                text={"format": FORMAT},
                reasoning={"effort": EFFORT},
                max_output_tokens=MAX_OUTPUT_TOKENS,
                store=False,
            )
    except OpenAIError as exc:
        messages = {
            400: "Vérifiez la configuration du modèle et du format de sortie.",
            401: "Vérifiez la clé OpenAI dans le fichier .env.",
            403: "Vérifiez les droits du projet OpenAI.",
            404: "Le modèle configuré est indisponible pour ce projet.",
            429: "Vérifiez le quota, les crédits et la limite de requêtes.",
        }
        raise NoteError(
            messages.get(
                getattr(exc, "status_code", None),
                "Connexion à OpenAI interrompue. Le diagnostic local reste disponible.",
            )
        ) from exc
    return _parse_response(response)


def _previous_note(payload):
    """Relire aussi une note de l'ancienne interface, sans nouvel appel facturé."""
    saved = st.session_state.get("luna_note")
    if not isinstance(saved, (tuple, list)) or len(saved) != 2 or saved[0] != payload:
        return None
    note = saved[1]
    if isinstance(note, dict):
        return note
    if not isinstance(note, str):
        return None

    # Compatibilité limitée au texte à cinq rubriques du format précédent.
    headers = (
        "Diagnostic général",
        "Dynamique récente",
        "Analyse du risque de marché",
        "Perspective historique",
        "Points de vigilance pour le gérant",
    )
    sections = []
    rest = " ".join(note.split())
    for i, heading in enumerate(headers, 1):
        split = re.split(rf"\s+{i}[.)]\s*{heading}\s*[:–-]?\s*", rest, maxsplit=1, flags=re.I)
        if len(split) != 2:
            return None
        before, rest = split
        sections.append(before)
    sections[0] = re.sub(r"^synthèse exécutive\s*[:–-]?\s*", "", sections[0], flags=re.I)
    points = re.split(r"(?<=[.!?])\s+(?=[A-ZÉÀÈ])", rest, maxsplit=2)
    if not all(sections) or not rest:
        return None
    return dict(zip(PARAGRAPHS, sections), vigilance=[{"titre": "", "action": p} for p in points])


# ---------------- 3. Affichage dans Streamlit ----------------

# Styles limités à la note. Les colonnes s'empilent sur un petit écran.
STYLES = """
<style>
.vc-note {
    --line: color-mix(in srgb, currentColor 16%, transparent);
    --accent: color-mix(in srgb, #00a38b 65%, currentColor);
    font-family: inherit;
    line-height: 1.55;
    overflow-wrap: anywhere;
}
.vc-note section, .vc-note div, .vc-note article {box-sizing: border-box;}
.vc-note .vc-title {font-size: 1.06rem; font-weight: 650; line-height: 1.3;}
.vc-note .vc-summary {
    background: color-mix(in srgb, #00a38b 8%, transparent);
    border-left: 4px solid #159883;
    padding: 18px 22px; border-radius: 3px 12px 12px 3px;
}
.vc-note .vc-summary .vc-title {color: var(--accent); margin-bottom: 6px;}
.vc-note .vc-prose {font-size: 1rem; line-height: 1.56;}
.vc-note .vc-actions {border:1px solid var(--line); padding: 18px 22px; border-radius: 12px; margin-top: 16px;}
.vc-note .vc-list, .vc-note .vc-details {display:grid; gap:18px 24px;}
.vc-note .vc-list {grid-template-columns: repeat(auto-fit, minmax(min(100%, 235px), 1fr)); margin-top:14px;}
.vc-note .vc-item {border-top: 1px solid var(--line); padding-top: 12px;}
.vc-note .vc-row {display:flex; gap:10px; align-items:baseline;}
.vc-note .vc-number {color:var(--accent); font-weight:750; font-size:.86rem; font-variant-numeric:tabular-nums;}
.vc-note .vc-name {font-weight:650; line-height:1.35; font-size:1rem;}
.vc-note .vc-body {margin-top:5px; font-size:.96rem; line-height:1.52;}
.vc-note .vc-details {grid-template-columns:repeat(auto-fit, minmax(min(100%, max(42%, 310px)), 1fr));}
.vc-note .vc-details .vc-name {color:var(--accent);}
@media (max-width:640px) {
    .vc-note .vc-actions, .vc-note .vc-summary {padding: 15px;}
    .vc-note .vc-list, .vc-note .vc-details {grid-template-columns: 1fr; gap: 14px;}
}
</style>
"""


def _clean(text):
    # Le texte issu du modèle est toujours échappé avant affichage.
    return escape(" ".join(text.split()))


def render_note(note):
    cards = []
    for rank, point in enumerate(note["vigilance"], 1):
        title = _clean(point["titre"]) or f"Priorité {rank}"
        cards.append(f"""
            <article class="vc-item">
              <div class="vc-row"><span class="vc-number">{rank:02d}</span>
              <div class="vc-name">{title}</div></div>
              <div class="vc-body">{_clean(point["action"])}</div>
            </article>""")
    st.html(
        STYLES
        + f"""
        <div class="vc-note">
          <section class="vc-summary" aria-label="Synthèse exécutive">
            <div class="vc-title" role="heading" aria-level="4">Synthèse exécutive</div>
            <div class="vc-prose">{_clean(note["synthese"])}</div>
          </section>
          <section class="vc-actions" aria-label="Points de vigilance">
            <div class="vc-title" role="heading" aria-level="4">Points de vigilance</div>
            <div class="vc-list">{"".join(cards)}</div>
          </section>
        </div>"""
    )

    with st.expander("Diagnostic détaillé", expanded=False):
        items = "".join(
            f'<article><div class="vc-name">{label}</div>'
            f'<div class="vc-body">{_clean(note[field])}</div></article>'
            for field, label in DETAILS.items()
        )
        st.html(f'<div class="vc-note"><div class="vc-details">{items}</div></div>')


def _transparency(data, has_note):
    title = "Données transmises à l’IA" if has_note else "Vérifier les données avant envoi"
    with st.expander(title, expanded=False):
        st.caption(
            "Le bouton de génération envoie ces indicateurs et la consigne à OpenAI. "
            "La clé sert uniquement à l’authentification."
        )
        tab_data, tab_prompt = st.tabs(["Indicateurs JSON", "Consigne du modèle"])
        with tab_data:
            st.json(data, expanded=1)
        with tab_prompt:
            st.code(PROMPT, language=None, wrap_lines=True)


def show_ai_note(history, risk, stats, events, cone, *args, **kwargs):
    """Afficher la note courante sans relancer le modèle lors des interactions."""
    data = build_payload(history, risk, stats, events, cone)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False)
    note = _previous_note(payload)
    date = pd.Timestamp(data["date"])
    subtitle = f"{data['actif']} · {date:%d/%m/%Y} · {data['horizon_seances']} séances · GPT-6 Luna"
    context = data["actif_horizon_choisi"]
    disabled_message = None
    key = None
    if context["observations_passees"] < 252:
        disabled_message = "Historique insuffisant pour interpréter le rang de volatilité."
    else:
        try:
            from importlib.util import find_spec

            if find_spec("openai") is None:
                raise ImportError
            key = _api_key()
            if not key:
                disabled_message = "Pour activer la génération, renseignez OPENAI_API_KEY dans .env puis rechargez la page."
        except ImportError:
            disabled_message = "Pour activer la note, installez openai et python-dotenv."
        except (OSError, UnicodeError):
            disabled_message = "Vérifiez les droits et l’encodage du fichier .env."

    with st.container(key="vc_luna_panel"):
        st.divider()
        left, right = st.columns([3, 1], vertical_alignment="center")
        with left:
            st.markdown("#### Note au gérant")
            st.caption(subtitle)
        clicked = right.button(
            "Actualiser la note" if note else "Générer la note",
            key="vc_luna_generate",
            type="secondary" if note else "primary",
            disabled=bool(disabled_message),
            help="Un clic lance une requête à l’API OpenAI qui peut entraîner des frais.",
            width="stretch",
        )
        if disabled_message:
            st.caption(disabled_message)
        if clicked and key:
            try:
                with st.spinner("Rédaction de la note en cours…"):
                    fresh_note = generate_note(payload, key)
                st.session_state["luna_note"] = (payload, fresh_note)
                if note is None:
                    # Mettre à jour le libellé du bouton à la première génération.
                    st.rerun()
                note = fresh_note
            except NoteError as error:
                message = (
                    " La dernière note complète de cette sélection est conservée." if note else ""
                )
                st.warning(str(error) + message)
        if note:
            render_note(note)
        _transparency(data, note is not None)
        if note:
            count = context["episodes_termines"]
            if count == 0:
                limit = "Aucun épisode terminé sur cet horizon. La durée médiane est indisponible."
            else:
                sample = "un seul épisode terminé" if count == 1 else f"{count} épisodes terminés"
                limit = f"La médiane repose sur {sample}. Elle ne prédit pas la durée restante."
            st.caption(
                "**Limites de l’analyse**  \n"
                + limit
                + " Le lien au DAX ne démontre aucune causalité. Vérifiez cette note générée par IA avant diffusion."
            )
