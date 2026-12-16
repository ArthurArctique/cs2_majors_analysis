# Des démos CS2 à un CSV, une ligne par round

La pipeline lit un zip de démos de Major (`.dem`) et écrit un seul CSV. Chaque ligne est un round : ce que l'on sait avant le résultat, puis le vainqueur et le site où la bombe est posée.

## Utiliser la pipeline

Il faut Python 3.11 ou plus récent.

1. Récupérer la branche :

   ```bash
   git clone -b pipeline https://github.com/ArthurArctique/cs2_majors_analysis.git
   ```

2. Créer un dossier `demos` dans le dépôt et y mettre le zip de démos, **sans le dézipper**. Git ignore ce dossier : les démos ne partent pas sur GitHub.
3. Ouvrir [pipeline.ipynb](pipeline.ipynb) et tout exécuter.

Le résultat est `sortie/tous_les_rounds.csv`.

**Sans notebook**, dans un terminal ouvert dans le dépôt :

```bash
pip install -r requirements.txt
python pipeline.py demos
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
| `PROCESSUS` | `--processus` | Nombre de matchs traités en même temps, 3 par défaut |
| | `--sortie` | Le dossier des résultats, `sortie` par défaut |

## Résultats

| Dans `sortie/` | Contenu |
|---|---|
| `tous_les_rounds.csv` | Le fichier pour les modèles |
| `rapport.csv` | Une ligne par démo : score, nombre de rounds, et `ok`, `à vérifier` ou `échec` avec la raison |
| `par_match/` | Un CSV par match, réutilisé si on relance |

Dans `tous_les_rounds.csv` :

- **À prédire** : `vainqueur` (`T` ou `CT`) et `site` (0 : pas de pose, 1 : A, 2 : B).
- **Fin des noms** : `_T` et `_CT` pour l'équipe qui joue ce camp, `_prec` pour les rounds précédents de cette équipe sur la même carte, `_30s` pour le round en cours à 30 s. Sans `_prec` ni `_30s`, c'est ce que l'on sait à la fin du freeze time.
- **`match`** : toutes les cartes d'un match portent le même nom. Ne jamais les séparer entre entraînement et test.
- **`jeu`** : `train` ou `test`, selon le réglage `TEST`. Les matchs de test ne servent pas à calculer `defaite_vs_eco` et `awper_comp`.
- **À retirer avant d'entraîner** : `match`, `major`, `jeu`, `round`, `equipe_T`, `equipe_CT`, `awper_T` et `awper_CT`.

Chaque calcul est expliqué dans [02_dem_vers_csv.ipynb](notebooks/02_dem_vers_csv.ipynb).

## Relancer

- **Après un arrêt** : la pipeline reprend où elle en était et retente les échecs.
- **Avec d'autres démos** : leurs matchs s'ajoutent à ceux déjà traités. Un match qui reçoit une nouvelle carte est refait.
- **Avec un autre `TEST`** : rien n'est recalculé, seul le CSV final est refait.
- **Pour repartir de zéro** : supprimer le dossier `sortie`.

Compter environ 11 s par démo (Mac, 10 cœurs), donc 1 h 30 pour 500 démos, et 2 Go de disque par match en cours. Les démos extraites sont effacées au fur et à mesure.

## Dans le dépôt

| Fichier | Rôle |
|---|---|
| `pipeline.ipynb` | Lance la pipeline et montre le résultat |
| `pipeline.py` | Ouvre les archives et traite les matchs |
| `calculs.py` | Calcule les colonnes d'une démo |
| `notebooks/02_dem_vers_csv.ipynb` | Les mêmes calculs, expliqués pas à pas sur une démo |
| `donnees_externes/top10_valve.csv` | Le top 10 du classement Valve avant chaque Major (il n'existe pas pour Copenhague 2024) |
| `donnees_rounds/` | Un exemple de résultat, pour une démo |

Les premiers essais (notebooks 00 et 01, tables brutes d'awpy, démo d'exemple) sont sur la branche `data/demos`.
