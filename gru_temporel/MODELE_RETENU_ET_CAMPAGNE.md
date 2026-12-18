# Fonctionnement de la campagne GPU et modèles retenus

Ce document explique concrètement **comment fonctionne le mode `campagne_gpu`** de [gru.ipynb](gru.ipynb), **quel modèle a produit les résultats finaux** de [`campagne_2026-12-18_14h14`](sortie/campagne_2026-12-18_14h14/bilan_ensemble.json), et **quels paramètres exacts** utiliser si l'on veut ne garder qu'un seul modèle (Transformer ou GRU) ou l'ensemble complet.

---

## 1. Quel modèle a été gardé à la fin de la campagne ?

La campagne ne s'est pas contentée de tester 25 modèles pour jeter les 24 perdants : elle a gardé **un comité de vote pondéré (le « Super-Ensemble »)** formé des **4 meilleures architectures complémentaires**, chacune entraînée avec **4 graines aléatoires différentes** (**16 réseaux au total**).

- **Les prédictions enregistrées** dans `predictions_validation.parquet` (**MSE = 0,6406**, **75,72 %** sur le vainqueur, **60,87 %** sur le site) et dans `predictions_oof_10plis.parquet` (**MSE = 0,6348** sur 8 172 rounds) sont **la moyenne pondérée des probabilités de ces 16 réseaux**.
- **Si l'on veut ne citer ou relancer qu'UN SEUL modèle individuel :**
  - **Le champion toutes catégories (#1 sur 25 en validation croisée)** est le **Transformer causal `20_transf_d64_l2_h4`** (`MSE CV = 0,6403 ± 0,0043`, 91 844 poids).
  - **Le meilleur GRU individuel (#6 sur 25)** est le **GRU à entrée directe `10_gru_direct_h96`** (`MSE CV = 0,6454 ± 0,0054`, 64 324 poids — c'est aussi le modèle individuel dont les poids `state_dict` sont stockés en référence dans `poids.pt` avec la fiche des 4 membres).

---

## 2. Les paramètres exacts des 4 architectures retenues dans le Super-Ensemble

Tous ces modèles utilisent les mêmes **124 entrées standardisées** (`NORMALISATION = 'standard'`, `CASES_VIDES = 'mediane'`, les 8 colonnes de `RETIRER` écartées), `DROPOUT_SORTIE = True`, `PERTE = 'cross-entropy'`, `POIDS_SITE = 1.0`, `PATIENCE_LR = 6`, `CLIP_GRAD = 1.0`, `BATCH = 64`.

Voici ce qui les différencie et **leur poids dans le vote final** (appris automatiquement sur `train` seul, sans jamais regarder la validation) :

| Modèle retenu | Architecture | `TAILLE_ENTREE` | `HIDDEN_SIZE` | `NUM_LAYERS` | `NHEAD` | `DROPOUT` | `NORM_SORTIE` | `LR` | `WEIGHT_DECAY` | Poids du réseau | Graines | **Vote Vainqueur** | **Vote Site** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **`20_transf_d64_l2_h4`** *(#1 CV)* | `Transformer` causal | — *(linéaire 64)* | **64** | **2** | **4** | **0,20** | `True` | `0,0005` | `0,05` | 91 844 | 4 | **30 %** | **40 %** |
| **`25_transformer_h96_l2_do25`** *(#2 CV)* | `Transformer` causal | — *(linéaire 96)* | **96** | **2** | **4** | **0,25** | `True` | `0,0010` | `0,05` | 199 204 | 4 | **25 %** | **35 %** |
| **`10_gru_direct_h96`** *(#6 CV, 1er GRU)* | `GRU` | **`None`** *(direct)* | **96** | **1** | — | **0,25** | `False` | `0,0005` | `0,06` | 64 324 | 4 | **40 %** | **15 %** |
| **`17_lstm_h96_l1_ce`** *(#16 CV, 1er LSTM)* | `LSTM` | **96** | **96** | **1** | — | **0,30** | `False` | `0,0005` | `0,06` | 86 884 | 4 | **5 %** | **10 %** |

### Comment se calcule la prédiction finale du Super-Ensemble à chaque seconde $t$ ?

1. Pour chacune des 4 architectures $m \in \{1, 2, 3, 4\}$, on moyenne d'abord les probabilités données par ses **4 graines** (*bagging*, qui gomme le hasard de l'initialisation des poids) :
   $$\bar{p}_m(\text{T gagne}) = \frac{1}{4}\sum_{g=1}^{4} p_{m,g}(\text{T gagne}) \qquad \bar{q}_m(\text{site}) = \frac{1}{4}\sum_{g=1}^{4} q_{m,g}(\text{site})$$
2. Puis on combine les 4 architectures avec leurs poids de vote (*blending*) :
   $$P_{\text{final}}(\text{T gagne}) = 0{,}40\,\bar{p}_{\text{GRU}} + 0{,}05\,\bar{p}_{\text{LSTM}} + 0{,}30\,\bar{p}_{\text{Transf64}} + 0{,}25\,\bar{p}_{\text{Transf96}}$$
   $$Q_{\text{final}}(\text{site}) = 0{,}15\,\bar{q}_{\text{GRU}} + 0{,}10\,\bar{q}_{\text{LSTM}} + 0{,}40\,\bar{q}_{\text{Transf64}} + 0{,}35\,\bar{q}_{\text{Transf96}}$$

**Ce que montre cette répartition des votes :**
- Sur le **vainqueur**, le GRU (40 %) et les Transformers causaux (55 %) font jeu égal et se complètent très bien.
- Sur le **site de pose**, les **Transformers causaux pèsent 75 % du vote** : contrairement au GRU qui compresse tout le passé dans un seul vecteur $h_t$, l'attention multi-têtes relit directement chaque seconde précédente du round ($t = 0, 5, 10\dots$) et détecte mieux les prises de zone et les rotations.

### Pourquoi garder l'ensemble plutôt qu'un seul modèle ?

| Niveau d'agrégation | MSE (val 737 rounds) | Cross-entropy (val) | Vainqueur (val) | Site (val) | MSE (OOF 8 172 rounds) |
|---|---|---|---|---|---|
| 1 seul réseau, 1 graine (`10_gru_direct_h96`) | 0,6519 | 1,2846 | 75,17 % | 59,88 % | — |
| *Bagging* 4 graines — `17_lstm_h96_l1_ce` | 0,6460 | 1,2741 | 75,08 % | 60,28 % | 0,6446 *(1 graine/pli)* |
| *Bagging* 4 graines — `10_gru_direct_h96` | 0,6450 | 1,2728 | 75,36 % | 60,50 % | 0,6424 *(1 graine/pli)* |
| *Bagging* 4 graines — `20_transf_d64_l2_h4` | 0,6427 | 1,2681 | 75,38 % | 60,68 % | 0,6379 *(1 graine/pli)* |
| *Bagging* 4 graines — `25_transformer_h96_l2_do25` | 0,6418 | 1,2658 | 75,40 % | 60,76 % | 0,6398 *(1 graine/pli)* |
| **Super-Ensemble hybride (les 16 réseaux)** | **0,6406** | **1,2642** | **75,72 %** | **60,87 %** | **0,6348** |

À chaque étape (passer d'une graine à 4 graines, puis mélanger GRU + LSTM + Transformers), l'erreur baisse sur les deux jeux d'évaluation.

---

## 3. Comment fonctionne la campagne étape par étape ?

```mermaid
flowchart LR
    D["train : 213 matchs\n(7 435 rounds)"] --> P1
    V["validation : 20 matchs\n(737 rounds, mise de côté)"] -. "jamais vue en\nPhases 1, 2 et 3a" .-> P3B
    subgraph Campagne["Campagne GPU (266 modèles entraînés sur 8 flux CUDA)"]
        P1["Phase 1 : Tuning CV 5 plis\n25 configs × 5 plis = 125 modèles\nClassement honnête sur train"] --> P2["Phase 2 : Ablation CV 5 plis\n17 jeux de colonnes × 5 plis = 85 modèles\nImportance des 9 familles"]
        P1 --> P3A["Phase 3a : OOF 10 plis\n4 meilleures archis × 10 plis = 40 modèles\nScore sur 8 172 rounds + poids du vote"]
        P3A --> P3B["Phase 3b : Super-Ensemble\n4 archis × 4 graines = 16 modèles\nentraînés sur train, évalués sur val"]
    end
```

1. **Parallélisme GPU (`PARALLELE_GPU = 8`)** : un seul modèle temporel est trop petit pour occuper tous les cœurs d'une RTX 5070. Le moteur `entrainer_taches_gpu` fait tourner **8 modèles indépendants en même temps** dans 8 files matérielles CUDA (`torch.cuda.Stream`).
2. **Phase 1 — Tuning sans toucher à la validation (`125 modèles`)** : les 213 matchs de `train` sont coupés en **5 plis groupés par match** (`GroupKFold` : aucun match n'est coupé en deux). Chaque configuration est entraînée 5 fois (sur 4/5 des matchs, évaluée sur le 1/5 restant). Cela évite de « sur-régler » les hyperparamètres sur les 20 petits matchs de la validation fixe. Après les 24 configurations du catalogue initial, l'algorithme mute les meilleures (c'est ainsi qu'est né `25_transformer_h96_l2_do25`, classé #2 !).
3. **Phase 2 — Ablation des familles de variables (`85 modèles`)** : on prend le champion de la Phase 1 (`20_transf_d64_l2_h4`) et on réentraîne sur les 5 plis en retirant une famille de colonnes à la fois, puis en les ajoutant une par une. Résultat majeur : **les positions/mouvements font gagner +9 points sur le site**, **les vivants/matériel +10,5 points sur le vainqueur**, tandis que **les 19 colonnes de grenades/utilitaires dégradent légèrement la MSE** (`0,6386` sans elles contre `0,6412` avec elles).
4. **Phase 3a — Évaluation Out-Of-Fold sur 8 172 rounds et poids de vote (`40 modèles`)** : on garde le meilleur modèle de chaque famille (`GRU`, `LSTM`, `Transformer`) + le 2e meilleur global, et on fait une validation croisée à **10 plis groupés par match** sur tous les rounds hors test (8 172 rounds). Sur les seuls rounds de `train`, une grille cherche les poids de vote ($w_1, w_2, w_3, w_4 \ge 0$, somme = 1) qui minimisent la MSE.
5. **Phase 3b — Super-Ensemble final sur la validation fixe (`16 modèles`)** : ces 4 architectures sont réentraînées sur l'intégralité de `train` avec plusieurs graines aléatoires, puis leurs prédictions combinées avec les poids de vote sont évaluées sur les **20 matchs de `validation` (737 rounds)** — qui n'ont servi ni à l'apprentissage, ni au choix des hyperparamètres, ni au choix des poids de vote.

---

## 4. Réglages prêts à copier pour relancer UN SEUL modèle en 5 s (`MODE = 'essai_unique'`)

Si tu veux lancer un modèle unique rapide dans la partie **2. Configuration** de [gru.ipynb](gru.ipynb) :

### Option A — Le meilleur modèle individuel toutes architectures (`20_transf_d64_l2_h4`, Transformer causal)
```python
MODE = 'essai_unique'
ARCHITECTURE = 'Transformer'
HIDDEN_SIZE = 64
NUM_LAYERS = 2
NHEAD = 4
DROPOUT = 0.20
NORM_SORTIE = True
DROPOUT_SORTIE = True
PERTE = 'cross-entropy'
POIDS_SITE = 1.0
LR = 0.0005
PATIENCE_LR = 6
WEIGHT_DECAY = 0.05
CLIP_GRAD = 1.0
BATCH = 64
EPOQUES = 70
PATIENCE = 14
```

### Option B — Le meilleur GRU individuel (`10_gru_direct_h96`, sans couche d'entrée)
```python
MODE = 'essai_unique'
ARCHITECTURE = 'GRU'
TAILLE_ENTREE = None           # le GRU lit directement les 124 colonnes
HIDDEN_SIZE = 96
NUM_LAYERS = 1
DROPOUT = 0.25
NORM_SORTIE = False
DROPOUT_SORTIE = True
PERTE = 'cross-entropy'
POIDS_SITE = 1.0
LR = 0.0005
PATIENCE_LR = 6
WEIGHT_DECAY = 0.06
CLIP_GRAD = 1.0
BATCH = 64
EPOQUES = 70
PATIENCE = 14
```

*(Astuce issue de la Phase 2 : tu peux en plus ajouter les 19 colonnes de `grenades_utilitaires` dans `RETIRER` pour tester le gain de parcimonie observé pendant l'ablation.)*
