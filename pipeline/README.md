# Pipeline : un zip de démos → un CSV

Une ligne = un round. Les colonnes sont celles du notebook [02_dem_vers_csv.ipynb](../notebooks/02_dem_vers_csv.ipynb), qui explique chaque calcul sur une démo. La pipeline fait la même chose sur toutes les démos d'un zip.

```bash
pip install -r pipeline/requirements.txt
python pipeline/pipeline.py demos.zip --major singapour_2026
```

## Le zip

```
demos.zip
├── equipe1-vs-equipe2.zip                  un match
│   ├── equipe1-vs-equipe2-m1-mirage.dem    une carte
│   └── equipe1-vs-equipe2-m2-nuke.dem
└── equipe3-vs-equipe4.zip
```

- Des `.dem` directement dans le zip marchent aussi, et un dossier à la place du zip aussi.
- Les archives des matchs peuvent être des `.rar`. Ils sont lus avec `bsdtar` : déjà là sur macOS, `apt install libarchive-tools` sur Linux.
- Une carte coupée en deux fichiers (`-p1.dem` et `-p2.dem`) est recollée.
- Garder les zips hors du dépôt : ils sont trop lourds pour GitHub.

## Les options

| Option | Rôle |
|---|---|
| `--major` | Le Major des démos. Inutile si la ville est dans le nom du zip, d'un dossier ou des archives |
| `--test` | Les matchs gardés pour le test : un Major (`--test singapour_2026`) ou un morceau de leur nom |
| `--processus` | Nombre de matchs traités en même temps, 3 par défaut |
| `--sortie` | Dossier des résultats, `pipeline/sortie/` par défaut |

## Les résultats

| Fichier | Contenu |
|---|---|
| `tous_les_rounds.csv` | Le fichier pour les modèles |
| `rapport.csv` | Une ligne par démo : score, nombre de rounds, et `ok`, `à vérifier` ou `échec` avec la raison |
| `par_match/` | Un CSV par match, réutilisé si on relance |

- `match` : le match entier. Toutes ses cartes portent le même nom, pour ne jamais être séparées entre entraînement et test.
- `jeu` : `train` ou `test`, selon `--test`. Les matchs de test ne servent pas à calculer `defaite_vs_eco` et `awper_comp`.
- Les colonnes `_prec` repartent de zéro à chaque carte.
- À retirer avant d'entraîner : `match`, `major`, `jeu`, `round`, `equipe_*`, `awper_*`.

## Relancer

- **Après un arrêt** : la même commande reprend où elle en était, et retente les échecs.
- **Avec un autre zip** : ses matchs s'ajoutent à ceux déjà traités.
- **Avec un autre `--test`** : rien n'est recalculé, seul le CSV final est refait.
- **Pour tout refaire** : supprimer `pipeline/sortie/`.

Compter environ 11 s par démo (Mac, 10 cœurs), donc 1 h 30 pour 500 démos, et 2 Go de disque par match en cours. Les démos extraites sont effacées au fur et à mesure.
