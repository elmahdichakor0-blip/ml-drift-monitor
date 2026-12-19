# ml-drift-monitor

Service minimal de surveillance de la dérive des données (*data drift*) pour les modèles de machine learning tabulaires, utilisant l'indice **PSI** (*Population Stability Index*) et le test de **Kolmogorov-Smirnov (KS)**.

## Ce que fait ce dépôt

- **Calcul statistique (`src/drift_monitor/metrics.py`)** :
  - `calculate_psi` (découpage par quantiles sur la référence, gestion des `NaN`/`inf` et des séries constantes).
  - `calculate_ks` via `scipy.stats.ks_2samp`.
  - `evaluate_feature_drift` qui combine les seuils PSI et la `p-value` KS pour retourner `OK`, `WARNING` ou `DRIFT`.
- **API REST (`src/drift_monitor/api.py` & `src/drift_monitor/schemas.py`)** :
  - `GET /health` : vérification de disponibilité du service.
  - `POST /analyze` : validation stricte via Pydantic, évaluation par variable et statut global.
- **Tests automatisés (`tests/`)** :
  - Tests unitaires du moteur statistique (`test_metrics.py`).
  - Tests asynchrones de l'API avec `httpx.ASGITransport` (`test_api.py`).
- **CI (`.github/workflows/ci.yml`)** :
  - Exécution automatique de `ruff check` et `pytest` à chaque `push` / `pull_request` sur `main`.

## Installation et exécution locale

Nécessite **Python 3.12+** et **uv**.

```bash
# Installer les dépendances
uv sync --dev

# Lancer les tests
uv run pytest -v

# Vérifier le lint
uv run ruff check src/ tests/
```

## Exemple d'utilisation de `POST /analyze`

Payload JSON :

```json
{
  "features": {
    "age": {
      "reference": [22, 25, 29, 31, 35, 40, 42, 45, 50, 55],
      "current": [21, 24, 28, 32, 36, 39, 43, 46, 51, 56]
    }
  },
  "bins": 5,
  "psi_warning": 0.1,
  "psi_drift": 0.25,
  "alpha": 0.05
}
```

## Limites actuelles

- Supporte uniquement des **variables numériques** (pas de données catégorielles, textuelles ou d'images).
- Fonctionne par **lots (*batch*)** via requête JSON ; pas de streaming temps réel.
- Aucune base de données, aucun stockage d'historique ni système d'alerting (e-mail/Slack).
- Pas d'authentification ni de rate limiting intégrés (à ajouter devant l'API avant toute exposition publique).
