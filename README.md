# Vol Context

## Démonstration en ligne

L'application est disponible en ligne et peut être testée
directement sans installation locale.

**[Accéder à Vol Context](https://volcontext.streamlit.app/)**

**Dashboard interactif d’analyse historique de la volatilité financière.**

Vol Context est un outil d'aide à l'analyse du risque conçu pour replacer la volatilité d'un actif dans son contexte historique et celui de son marché de référence. Le projet étudie l'action SMA Solar Technology (S92.DE) et la compare à l'indice allemand DAX (^GDAXI).

## Objectifs

Le projet répond à trois questions principales :

1. **La volatilité actuelle est-elle inhabituelle ?** Comparer son niveau à sa distribution historique.
2. **Quelle part du risque est associée au marché ?** Mesurer la part de variance des rendements de SMA Solar expliquée par le DAX.
3. **Combien de temps durent les épisodes de forte volatilité ?** Étudier les durées historiques de retour à la normale, en tenant compte des épisodes encore ouverts.

## Données

| Paramètre | Choix |
| --- | --- |
| Actif étudié | SMA Solar Technology — `S92.DE` |
| Indice de référence | DAX — `^GDAXI` |
| Source | Yahoo Finance, via `yfinance` |
| Historique | 10 ans glissants à la date du téléchargement |
| Fréquence | Journalière |
| Stockage | Parquet |

Les données sont nettoyées, contrôlées par rapport au calendrier boursier et alignées sur les séances communes aux deux actifs.

## Fonctionnalités

- Comparaison des prix, avec possibilité d'affichage en base 100.
- Volatilités annualisées sur 20, 60 et 252 séances.
- Percentiles historiques, ratios sur médiane et régimes de volatilité.
- Cône de volatilité historique.
- Régression glissante SMA Solar / DAX : alpha, bêta, R² et décomposition de la variance.
- Détection et suivi des épisodes de volatilité exceptionnelle.
- Analyse des durées de récupération et estimation de Kaplan–Meier.
- Filtres interactifs par actif, horizon, date d'analyse et période d'affichage.
- Export CSV des épisodes et génération de graphiques HTML.
- Note d'analyse au gérant, générée à la demande via l'API OpenAI (facultative).

## Méthodologie

### 1. Contexte historique de volatilité

Les rendements logarithmiques sont calculés à partir des prix. La volatilité annualisée correspond à l'écart-type des rendements sur une fenêtre glissante, multiplié par la racine carrée de 252.

Les niveaux observés sont comparés aux observations antérieures, avec un minimum de 252 observations passées pour les statistiques de contexte.

| Percentile historique | Régime |
| --- | --- |
| P < 25 | Faible |
| 25 ≤ P < 75 | Normal |
| 75 ≤ P < 90 | Élevé |
| P ≥ 90 | Exceptionnel |

### 2. Décomposition du risque

Une régression linéaire glissante des rendements de SMA Solar sur ceux du DAX permet d'estimer la sensibilité au marché (bêta), la part de variance expliquée (R²) et la part résiduelle (1 − R²).

Cette décomposition mesure une association statistique, et non une relation causale.

### 3. Épisodes et retour à la normale

Un épisode débute lorsque la volatilité atteint ou dépasse le 90e percentile de son historique. Il se termine lorsque la volatilité passe strictement sous le 75e percentile mémorisé à l'ouverture de l'épisode.

Les durées sont mesurées en séances boursières. Les épisodes non terminés sont traités comme des observations censurées à droite dans l'estimation de Kaplan–Meier.

Les calculs associés à une date d'analyse n'utilisent pas d'observations postérieures à cette date.

## Installation

Prérequis : Python, pip et une connexion Internet pour télécharger les données. Python 3.10 est un point de départ recommandé ; utiliser une version compatible avec les dépendances du projet.

Depuis la racine du projet, créer un environnement virtuel :

```bash
python -m venv .venv
```

Activation sous Windows (PowerShell) :

```powershell
.\.venv\Scripts\Activate.ps1
```

Activation sous Linux ou macOS :

```bash
source .venv/bin/activate
```

Installer les dépendances :

```bash
python -m pip install -r requirements.txt
```

Installer également le moteur Parquet s'il n'est pas déjà présent :

```bash
python -m pip install pyarrow
```

## Exécution

### Lancer le pipeline et le dashboard

```bash
python main.py --app
```

Cette commande télécharge les données si elles sont absentes, exécute le pipeline analytique et lance l'application Streamlit. Le dashboard est accessible à l'adresse indiquée dans le terminal, généralement `http://localhost:8501`.

### Actualiser les données et relancer l'application

```bash
python main.py --refresh --app
```

### Exécuter uniquement le pipeline de calcul

```bash
python main.py
```

### Relancer uniquement le dashboard

Une fois les fichiers de données calculés :

```bash
python -m streamlit run app.py
```

## Note d'analyse assistée par IA (facultative)

Le dashboard propose une note au gérant fondée sur les indicateurs calculés par le pipeline. Pour activer cette fonctionnalité, créer un fichier `.env` à la racine du projet :

```dotenv
OPENAI_API_KEY=votre_cle_api
```

La génération est déclenchée uniquement sur clic et transmet à l'API OpenAI les indicateurs sélectionnés et la consigne d'analyse. Elle nécessite une clé valide, un accès au modèle configuré dans `src/ai_luna.py` et peut entraîner des frais d'API.

Le dashboard et les calculs statistiques fonctionnent sans clé API. Ne jamais publier le fichier `.env` ni une clé API dans le dépôt Git.

## Architecture du projet

```text
Vol_Context/
├── app.py                  # Dashboard Streamlit
├── main.py                 # Orchestration du pipeline
├── requirements.txt        # Dépendances Python
├── README.md
├── src/
│   ├── config.py           # Paramètres et chemins
│   ├── get_data.py         # Téléchargement des données
│   ├── data.py             # Nettoyage et alignement
│   ├── volatility.py       # Volatilités et contexte historique
│   ├── market_model.py     # Régression et décomposition du risque
│   ├── events.py           # Détection des épisodes
│   ├── recovery.py         # Analyse de la récupération
│   ├── charts.py           # Visualisations Plotly
│   └── ai_luna.py          # Note d'analyse assistée par IA
├── data/                   # Généré lors de l'exécution
│   ├── raw/                # Données téléchargées
│   └── processed/          # Résultats des calculs
└── outputs/                # Généré lors de l'exécution
    └── charts/             # Graphiques HTML
```

Flux de traitement :

```mermaid
flowchart TD
    A[Yahoo Finance] --> B[Nettoyage et alignement]
    B --> C[Volatilité et contexte historique]
    C --> D[Modèle de marché]
    D --> E[Détection des épisodes]
    E --> F[Analyse de récupération]
    F --> G[Graphiques et dashboard]
    G --> H[Note IA facultative]
```

## Technologies

- **Python** — traitement et orchestration.
- **Pandas, NumPy** — calculs statistiques et séries temporelles.
- **Yahoo Finance / yfinance, exchange-calendars** — données et calendrier boursier.
- **Streamlit, Plotly** — interface interactive et visualisations.
- **Parquet / PyArrow** — stockage des données.
- **OpenAI API, python-dotenv** — génération facultative de la note d'analyse.

## Limites
Pour cette première version, j’ai utilisé l’API OpenAI afin de bénéficier de l’avis d’un modèle comme ChatGPT sur les indicateurs calculés et de mieux apprécier le niveau de risque. ChatGPT reste cependant un modèle généraliste et ses analyses peuvent manquer de précision dans le domaine financier.
J’aimerais, par la suite, développer un outil d’IA avec un modèle spécialisé dans l’analyse de la volatilité et du risque financier. L’idée serait d’adapter ce modèle aux besoins du gérant et de vérifier la qualité de ses analyses à partir de données historiques.
## Utilisation de l’intelligence artificielle
J’ai utilisé des outils d’intelligence artificielle à différentes étapes du projet, notamment pour faciliter le développement, résoudre certaines difficultés techniques et améliorer la présentation des résultats. L’IA m’a également permis d’explorer plusieurs pistes avant de retenir celles qui correspondaient le mieux au besoin du projet.

## Démonstration en ligne

L'application est disponible en ligne et peut être testée
directement sans installation locale.

**[Accéder à Vol Context](https://volcontext.streamlit.app/)**