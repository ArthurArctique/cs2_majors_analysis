# Des démos CS2 aux données d'entraînement

Le dépôt propose deux pipelines à partir des mêmes démos de Major (`.dem`), selon le type de modèle :

| Mode | Notebook | Terminal | Format de sortie | Usage |
|---|---|---|---|---|
| **Début du round** | [pipeline.ipynb](pipeline.ipynb) | `python pipeline.py demos` | `sortie/tous_les_rounds.csv` (**1 ligne = 1 round**, état à la fin du freeze time) | Modèles tabulaires R (`glm`, `glmnet`, `randomForest`, `gbm`, `nnet`) |
| **Temporel (1 ligne/s)** | [pipeline_temporel.ipynb](pipeline_temporel.ipynb) | `python pipeline_temporel.py demos` | `sortie_temporel/toutes_les_secondes.parquet` + `.csv` + `_10s.csv` (**1 ligne = 1 seconde**) | Réseau récurrent PyTorch (**GRU**) et comparaison temporelle dans R |

## Utiliser une pipeline

Il faut Python 3.11 ou plus récent.

1. Récupérer la branche :

   ```bash
   git clone -b pipeline https://github.com/ArthurArctique/cs2_majors_analysis.git
   ```

2. Créer un dossier `demos` dans le dépôt et y mettre le zip de démos, **sans le dézipper**. Git ignore ce dossier : les démos ne partent pas sur GitHub.
3. Ouvrir [pipeline.ipynb](pipeline.ipynb) (version début du round) ou [pipeline_temporel.ipynb](pipeline_temporel.ipynb) (version temporelle 1 ligne/s) et tout exécuter.

**Sans notebook**, dans un terminal ouvert dans le dépôt :

```bash
pip install -r requirements.txt
python pipeline.py demos             # version début de round -> sortie/
python pipeline_temporel.py demos    # version temporelle    -> sortie_temporel/
```

## Ranger les démos

```
demos/
└── singapour_2026.zip                      la ville du Major est dans le nom
    ├── mouz-vs-spirit.zip                  un match
    │   ├── mouz-vs-spirit-m1-mirage.dem    une carte
    │   └── mouz-vs-spirit-m2-nuke.dem
    └── vitality-vs-falcons.zip
```

- La ville peut être dans le nom du zip, d'un dossier ou des archives. `MAJOR` sert aux démos dont aucun nom ne donne la ville.
- S'il y a plusieurs zips dans `demos`, ils sont tous traités.
- Les archives `.rar` et `.7z` marchent aussi. Sur Linux, installer d'abord `libarchive-tools`.
- Des `.dem` sans archive marchent aussi. Ceux qui ont le même nom avant `-m1-mirage` forment un match.
- Une carte coupée en deux fichiers (`-p1.dem` et `-p2.dem`) est recollée.

## Réglages

| Notebook | Terminal | Rôle |
|---|---|---|
| `SOURCE` | premier argument | Le dossier des démos, ou le chemin d'un zip |
| `MAJOR` | `--major` | Le Major des démos sans nom de ville : `copenhague_2024`, `shanghai_2024`, `austin_2025`, `budapest_2025`, `cologne_2026` ou `singapour_2026` |
| `TEST` | `--test` | Les matchs gardés pour le test : un Major, ou un morceau du nom d'un match |
| `PAS` | `--pas` | *(temporel uniquement)* Pas en secondes entre deux lignes, `1` par défaut |
| `PROCESSUS` | `--processus` | Nombre de matchs traités en même temps, 3 par défaut |
| | `--sortie` | Le dossier des résultats (`sortie` ou `sortie_temporel` par défaut) |
| `ECRIRE_CSV` | `--sans-csv` | *(temporel uniquement)* Écrit aussi les CSV 1 s et 10 s (`True` par défaut) |

## Résultats

| Dans `sortie/` | Contenu |
|---|---|
| `tous_les_rounds.csv` | Le fichier pour les modèles |
| `rapport.csv` | Une ligne par démo : score, nombre de rounds, et `ok`, `à vérifier` ou `échec` avec la raison |
| `par_match/` | Un CSV par match, réutilisé si on relance |

Dans `tous_les_rounds.csv` :

- **À prédire** : `vainqueur` (`T` ou `CT`) et `site` (0 : pas de pose, 1 : A, 2 : B).
- **Fin des noms** : `_T` et `_CT` pour l'équipe qui joue ce camp, `_prec` pour les rounds précédents de cette équipe sur la même carte. Sans `_prec`, c'est ce que l'on sait à la fin du freeze time (ou le contexte avant le départ du round).
- **`match`** : toutes les cartes d'un match portent le même nom. Ne jamais les séparer entre entraînement et test.
- **`jeu`** : `train` ou `test`, selon le réglage `TEST`. Les matchs de test ne servent pas à calculer `defaite_vs_eco` et `awper_comp`.
- **À retirer avant d'entraîner** : `match`, `major`, `jeu`, `round`, `equipe_T`, `equipe_CT`, `awper_T` et `awper_CT`.

La liste complète et la définition des variables conservées sont dans [VARIABLES.md](VARIABLES.md), et chaque calcul est expliqué dans [02_dem_vers_csv.ipynb](notebooks/02_dem_vers_csv.ipynb).

### Début de round vs 30 s (limite sur `site`)

Une version précédente ajoutait 13 colonnes `_30s` mesurées 30 secondes après la fin du freeze time. Elles ont été retirées pour prédire strictement **dès le début du round**, sans aucune information sur le round en cours ni valeurs manquantes sur les rounds courts.

- **Pour `vainqueur`** : l'économie, l'équipement, l'écart de score, le momentum et l'historique `_prec` fournissent un vrai signal dès la fin du freeze time.
- **Pour `site`** (`0` / `1` / `2`) : prédire le site de pose avant que les joueurs ne bougent est beaucoup plus difficile, car aucun déplacement, prise de zone ni grenade du round n'est encore observé (le modèle ne dispose pour le site que de la carte, de `preference_A_T` et de l'économie).

## Résultats (version temporelle `sortie_temporel/`)

| Dans `sortie_temporel/` | Contenu |
|---|---|
| `toutes_les_secondes.parquet` | Le jeu complet (1 ligne/s, compact et rapide à charger dans PyTorch) |
| `toutes_les_secondes.csv` | Le même jeu en CSV |
| `toutes_les_secondes_10s.csv` | Sous-échantillon à 1 ligne toutes les 10 s (prêt pour R : `glmnet`, `randomForest`, `gbm`) |
| `rapport.csv` | Une ligne par démo : score, rounds, secondes, et état |
| `par_match/` | Un Parquet par match, réutilisé en cas de reprise |

- **Cibles et masque** : `vainqueur` / `T_gagne` (0/1) et `site` (0/1/2). La colonne `avant_pose` (`1` avant la pose, `0` à partir de la pose) sert de masque pour entraîner la prédiction du `site` (ne jamais la passer en entrée).
- **Description complète** : [VARIABLES_TEMPOREL.md](VARIABLES_TEMPOREL.md).

## Relancer

- **Après un arrêt** : la pipeline reprend où elle en était et retente les échecs.
- **Avec d'autres démos** : leurs matchs s'ajoutent à ceux déjà traités. Un match qui reçoit une nouvelle carte est refait.
- **Avec un autre `TEST`** : rien n'est recalculé, seul le CSV final est refait.
- **Pour repartir de zéro** : supprimer le dossier `sortie`.

Compter environ 11 s par démo (Mac, 10 cœurs), donc 1 h 30 pour 500 démos, et 2 Go de disque par match en cours. Les démos extraites sont effacées au fur et à mesure.

## Dans le dépôt

| Fichier | Rôle |
|---|---|
| `README.md` | Mode d'emploi des deux pipelines |
| `VARIABLES.md` | Liste et définition des variables début de round |
| `VARIABLES_TEMPOREL.md` | Liste et définition des variables temporelles (1 ligne/s) |
| `pipeline.ipynb` | Lance la pipeline début de round |
| `pipeline.py` | Ouvre les archives et traite les matchs (début de round) |
| `calculs.py` | Calcule les colonnes début de round d'une démo |
| `pipeline_temporel.ipynb` | Lance la pipeline temporelle (1 ligne/s) + modèles GRU / R |
| `pipeline_temporel.py` | Pipeline temporelle parallèle (Parquet + CSV 1 s et 10 s) |
| `calculs_temporel.py` | Calcule la table seconde par seconde d'une démo (projection NavMesh vectorisée) |
| `notebooks/02_dem_vers_csv.ipynb` | Les mêmes calculs, expliqués pas à pas sur une démo |
| `donnees_externes/top10_valve.csv` | Le top 10 du classement Valve avant chaque Major (il n'existe pas pour Copenhague 2024) |
| `donnees_rounds/` | Un exemple de résultat, pour une démo |

Les premiers essais (notebooks 00 et 01, tables brutes d'awpy, démo d'exemple) sont sur la branche `data/demos`.
