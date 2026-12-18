# cs2_majors_analysis

# Données

Ce projet utilise deux types de données : les **démos originales** (`.dem`), hébergées sur Kaggle, et les **tables produites par les pipelines** (`.parquet`), hébergées sur Hugging Face.

```
Démos .dem (Kaggle)  ──►  pipelines de ce dépôt  ──►  tables .parquet (Hugging Face)
```

## Données originales (`.dem`)

Les démos des matchs professionnels de CS2 sont réparties entre deux jeux de données Kaggle :

| Jeu de données | Contenu |
|---|---|
| [`projet-st11-stage3`](https://www.kaggle.com/datasets/malekbennabi/projet-st11-stage3) | Le stage 3 de cinq Majors |
| [`projet-st11`](https://www.kaggle.com/datasets/malekbennabi/projet-st11) | Les playoffs de ces Majors |

Les pipelines peuvent télécharger ces démos directement depuis Kaggle, sans compte. Chaque démo est effacée dès que sa table est calculée. Pour partir de démos déjà présentes sur ta machine, passe un dossier ou un zip en argument (voir le `README.md`).

## Données produites (`.parquet`)
Les fichiers résultats, au format Parquet, sont disponibles sur Hugging Face :

**<https://huggingface.co/datasets/Malekbennabi3/CS2_MAJOR>**

Le dépôt contient deux dossiers :

| Dossier | Granularité | Pipeline |
|---|---|---|
| `par_match/` | Données temporelles : une ligne toutes les **5 secondes** de round, un fichier par match | `temporel/pipeline_temporel.py` |
| `un_round_une_ligne/` | Données par round : **une ligne par round** | `un_round_une_ligne/pipeline_rounds.py` |

### Les lire

```python
import polars as pl

# une ligne toutes les 5 secondes
temporel = pl.read_parquet("hf://datasets/Malekbennabi3/CS2_MAJOR/par_match/*.parquet")

# une ligne par round
rounds = pl.read_parquet("hf://datasets/Malekbennabi3/CS2_MAJOR/un_round_une_ligne/*.parquet")
```

Avec `pandas` ou la bibliothèque `datasets` de Hugging Face, le principe est le même : il suffit de pointer vers les fichiers du dossier voulu.

## Les régénérer

Pour reproduire ces tables à partir des démos, suivre le `README.md` du dépôt :

```bash
# données temporelles
python temporel/pipeline_temporel.py --destination csv_temporel --pas 5

# données par round
python un_round_une_ligne/pipeline_rounds.py
```
