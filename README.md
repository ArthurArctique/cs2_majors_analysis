# Des démos CS2 aux données d'entraînement

À partir des démos des Majors de Counter-Strike 2 (`.dem`), prédire **qui gagne un round** et **où la bombe est posée**. Le dépôt fabrique les données de deux façons, chacune dans son dossier :

| | [un_round_une_ligne](un_round_une_ligne) | [temporel](temporel) |
|---|---|---|
| **Une ligne** | un round, vu à la fin du freeze time | 5 secondes d'un round |
| **Résultat** | un seul CSV et un Parquet | un CSV par match et un Parquet, équipes anonymisées |
| **Pour** | les modèles simples dans R | le GRU dans PyTorch, et les modèles simples dans R |
| **Démos** | les trois jeux Kaggle du projet, ou un dossier / zip / autre lien | les trois jeux Kaggle du projet, ou un dossier / zip / autre lien |
| **À lancer** | [pipeline_rounds.ipynb](un_round_une_ligne/pipeline_rounds.ipynb) | [pipeline_temporel.ipynb](temporel/pipeline_temporel.ipynb) |
| **Explications** | [VARIABLES.md](un_round_une_ligne/VARIABLES.md), et chaque calcul dans [02_dem_vers_csv.ipynb](un_round_une_ligne/02_dem_vers_csv.ipynb) | [VARIABLES.md](temporel/VARIABLES.md) : temporalité, variables ajoutées et recodées |

Le dossier [commun](commun) contient ce qui sert aux deux : lire une démo, trouver les matchs, et le type d'achat.

## Utiliser une pipeline

Il faut Python 3.11 ou plus récent.

1. Récupérer la branche :

   ```bash
   git clone -b pipeline https://github.com/ArthurArctique/cs2_majors_analysis.git
   ```

2. Ouvrir le notebook de la version voulue, regarder les réglages et tout exécuter.

**Sans notebook**, dans un terminal ouvert dans le dépôt :

```bash
pip install -r requirements.txt
python temporel/pipeline_temporel.py --destination dossier_des_csv
python un_round_une_ligne/pipeline_rounds.py --destination dossier_des_csv
```

Dans les deux cas, une barre de progression donne le nombre de matchs finis, le temps écoulé et le temps restant. Les démos qui posent problème s'affichent au-dessus.

## Les démos

### Depuis Kaggle

Les deux versions prennent toutes seules les trois jeux du projet par défaut :

- [projet-st11-stage3](https://www.kaggle.com/datasets/malekbennabi/projet-st11-stage3) : le stage 3 de cinq Majors (304 démos, 137 Go)
- [projet-st11](https://www.kaggle.com/datasets/malekbennabi/projet-st11) : leurs playoffs (94 démos, 44 Go)
- [cs2-exemple](https://www.kaggle.com/datasets/malekbennabi/cs2-exemple) : une carte de Singapour 2026

Pas besoin de compte. Les démos sont téléchargées un match à la fois, puis effacées : il suffit de 3 Go libres par match en cours.

Pour passer un autre lien Kaggle ou un dossier local à la place :

```bash
python un_round_une_ligne/pipeline_rounds.py https://www.kaggle.com/datasets/malekbennabi/projet-st11-stage3
```

### Depuis l'ordinateur

Créer un dossier `demos` dans le dépôt et y mettre le zip de démos, **sans le dézipper**. Git ignore ce dossier.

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
- Une démo dont la fin manque est lue jusqu'où elle va.

## Réglages

| Notebook | Terminal | Rôle |
|---|---|---|
| `SOURCE` | premier argument | Les trois jeux Kaggle du projet par défaut (`None` dans le notebook, aucun argument dans le terminal). Sinon un dossier, un zip ou un autre lien Kaggle (plusieurs possibles) |
| `MAJOR` | `--major` | Le Major des démos sans nom de ville : `copenhague_2024`, `shanghai_2024`, `austin_2025`, `budapest_2025`, `cologne_2026` ou `singapour_2026` |
| | `--test` | Optionnel (vide par défaut) : matchs à marquer en test dans la colonne `jeu` si besoin |
| `PROCESSUS` | `--processus` | Nombre de matchs traités en même temps, 3 par défaut |
| `PAS` | `--pas` | *Temporel* : secondes entre deux lignes, 5 par défaut |
| `DESTINATION` | `--destination` | Où écrire les fichiers finaux (CSV et Parquet), par exemple sur un disque externe |
| | `--sortie` | Le dossier de travail, `sortie` par défaut |

## Résultats

Git ignore tous les dossiers `sortie` : les données ne partent pas sur GitHub.

| Un round = une ligne | Contenu |
|---|---|
| `tous_les_rounds.csv` | Le fichier pour R ou Excel, dans `DESTINATION` (`un_round_une_ligne/sortie/` par défaut) |
| `tous_les_rounds.parquet` | Les mêmes lignes, plus rapides à ouvrir dans Python, dans `DESTINATION` |
| `un_round_une_ligne/sortie/rapport.csv` | Une ligne par démo : score, nombre de rounds, et `ok`, `incomplet`, `à vérifier` ou `échec` avec la raison |
| `un_round_une_ligne/sortie/par_match/` | Un CSV par match, réutilisé si on relance |

| Temporel | Contenu |
|---|---|
| `match_001.csv`, `match_002.csv`... | Un fichier par match, dans `DESTINATION` |
| `tous_les_matchs.parquet` | Les mêmes lignes en un seul fichier, plus rapide à ouvrir dans Python, dans `DESTINATION` |
| `temporel/sortie/5s/correspondance.csv` | Le vrai nom de chaque match et de ses deux équipes |
| `temporel/sortie/5s/rapport.csv` | Comme ci-dessus |
| `temporel/sortie/5s/par_match/` | Une table par match, réutilisée si on relance |

Dans les deux versions :

- **À prédire** : `vainqueur` (`T` ou `CT`) et `site` (0 : pas de pose, 1 : A, 2 : B).
- **Fin des noms** : `_T` et `_CT` pour l'équipe qui joue ce camp, `_prec` pour les rounds précédents de cette équipe sur la même carte.
- **`type_achat`** a les mêmes six niveaux, calculés par la même fonction.
- **`match`** : toutes les cartes d'un match portent le même nom. Ne jamais les séparer entre entraînement et test.
- **`jeu`** : `train` partout par défaut (le découpage train/test se fait plus tard lors de la modélisation ; `--test` reste optionnel et exclut alors les matchs de test du calcul de `defaite_vs_eco` et `awper_comp`).

## Relancer

- **Après un arrêt** : la pipeline reprend où elle en était et retente les échecs.
- **Avec d'autres démos** : leurs matchs s'ajoutent à ceux déjà traités. Un match qui reçoit une nouvelle carte est refait.
- **Avec un autre `TEST`** : rien n'est recalculé, seuls les fichiers finaux sont refaits.
- **Pour repartir de zéro** : supprimer le dossier `sortie`.

Temps de calcul sur un Mac M4 : environ 1 h 10 pour les 201 matchs de la version temporelle avec `--processus 5`, téléchargement compris. Pour la version « un round = une ligne », environ 20 s par démo.

## Dans le dépôt

```
commun/
    calculs.py              lire une démo : rounds, carte, économie, rating
    matchs.py               trouver les démos (dossier, zip, Kaggle) et les traiter match par match
    top10_valve.csv         le top 10 du classement Valve avant chaque Major (il n'existe pas pour Copenhague 2024)
un_round_une_ligne/
    pipeline_rounds.ipynb   à lancer
    pipeline_rounds.py      la même chose dans un terminal
    calculs_rounds.py       les colonnes d'un round
    02_dem_vers_csv.ipynb   les calculs expliqués pas à pas, sur une démo
    VARIABLES.md            la liste des colonnes
    exemple/                un exemple de résultat, pour une démo
temporel/
    pipeline_temporel.ipynb à lancer, avec les exemples PyTorch et R
    pipeline_temporel.py    la même chose dans un terminal
    calculs_temporel.py     les colonnes d'une ligne
    VARIABLES.md            la temporalité, les variables ajoutées et recodées, la liste des colonnes
```

Les premiers essais (notebooks 00 et 01, tables brutes d'awpy, démo d'exemple) sont sur la branche `data/demos`.
