# Convergence, architectures causales et campagne GPU

Ce document complète le [README](README.md) : il résume le diagnostic des premiers essais, présente les mécanismes ajoutés à [gru.ipynb](gru.ipynb) (`Dropout` en sortie, `ReduceLROnPlateau`, seuillage des gradients, architectures `GRU` / `LSTM` / `Transformer` causal) et détaille le mode **`MODE = 'campagne_gpu'`** conçu pour exploiter la carte graphique sur une session complète (~30 min réglables via `BUDGET_MINUTES`).

---

## 1. Enseignements des trois premiers essais

Sur la validation fixe de **20 matchs entiers (737 rounds)** :

| Essai | Réglages principaux | MSE val | Cross-entropy val | Vainqueur | Site (avant pose) | Constat |
|---|---|---|---|---|---|---|
| **1er essai** | 132 entrées, GRU `64 / 64`, `DROPOUT = 0.2`, `MSE`, `LR = 0.001` | 0,6517 | 1,2890 | **75,7 %** | **60,4 %** | Surapprend dès la 5e époque |
| **`2026-12-18_13h47`** | 124 entrées, GRU `48 / 32`, `LayerNorm`, double dropout `0.35`, `MSE`, `LR = 0.0003`, `BATCH = 128` | 0,6632 | 1,3196 | 74,7 % | 59,3 % | Plus de surapprentissage, mais **sous-apprentissage** (trop bridé en fin de round) |
| **`juste_milieu_ce`** | 124 entrées, GRU `64 / 64`, `DROPOUT = 0.25` entrée+sortie, `cross-entropy`, `LR = 0.0005`, `PATIENCE_LR = 6` | **0,6472** | **1,2804** | 75,2 % *(65,1 % à 0 s)* | **60,4 %** *(62,8 % à 45 s)* | **Meilleure MSE et meilleure CE**, sans les 4 colonnes de fuite inter-matchs |

Trois conclusions guident la suite :
1. **Entraîner en `cross-entropy` améliore même la `MSE` de validation** (`0,6472` contre `0,6517`), car la dérivée de la MSE après sigmoïde/softmax s'écrase sur les grosses erreurs confiantes.
2. **Retirer les 8 colonnes de `RETIRER`** (les 4 profils inter-matchs `defaite_vs_eco_*`, `awper_comp_*` et les 4 doublons colinéaires à $|r| \ge 0{,}999$) ne fait rien perdre en début de round (+1,2 point à 0 s sur le vainqueur).
3. **Sur 20 matchs de validation (737 rounds), le bruit d'échantillonnage vaut environ ± 3 points** : pour départager finement les architectures et aller plus bas en erreur, il faut croiser sur l'ensemble des matchs et moyenner plusieurs modèles (*ensembling*).

---

## 2. Trois architectures strictement causales (`ModeleTemporel`)

Dans [gru.ipynb](gru.ipynb), `ARCHITECTURE` accepte trois familles de réseaux qui respectent toutes la **causalité stricte** (un contrôle automatique en partie 4 vérifie qu'une modification arbitraire des lignes $t' \ge t_0$ ne change pas d'un seul bit les sorties aux instants $t < t_0$) :

- **`'GRU'`** (*Gated Recurrent Unit*) — mémoire $h_t$ contrôlée par deux portes (remise à zéro et mise à jour). Léger et rapide à converger.
- **`'LSTM'`** (*Long Short-Term Memory*) — sépare la cellule mémoire longue $c_t$ et l'état caché $h_t$ via trois portes, utile quand le pas `PAS` devient plus fin (`1 s` ou `2 s`).
- **`'Transformer'` causal** — projette chaque ligne en dimension `HIDDEN_SIZE` ($d_{\text{model}}$), ajoute un encodage positionnel sinusoïdal et empile `NUM_LAYERS` couches d'attention multi-têtes (`NHEAD`) munies d'un **masque triangulaire causal** (`generate_square_subsequent_mask`). Contrairement aux réseaux récurrents, il traite tous les pas de temps en parallèle sur les Tensor Cores du GPU et apporte une diversité précieuse lorsqu'on le combine aux réseaux récurrents dans un ensemble.

---

## 3. Fonctionnement de la campagne GPU (`MODE = 'campagne_gpu'`)

Tout le jeu temporel à `5 s` ne pèse que ~102 Mo en VRAM : un seul petit modèle récurrent n'occupe qu'une fraction des multiprocesseurs (SM) d'une RTX 5070. Le moteur `entrainer_taches_gpu` lance donc **`PARALLELE_GPU` (par défaut 8) modèles indépendants simultanément** dans des flux CUDA séparés (`torch.cuda.Stream`), sans synchronisation CPU-GPU bloquante à l'intérieur d'une époque.

Le budget temps **`BUDGET_MINUTES` (par défaut `30` min)** est réparti automatiquement en trois phases sans aucune fuite vers `validation` ni `test` :

```mermaid
flowchart TB
    P1["Phase 1 (~55 % du budget)\nRecherche CV à 5 plis par match sur train\n24 architectures GRU / LSTM / Transformer + mutations guidées"]
    P2["Phase 2 (~20 % du budget)\nAblation des 9 familles de variables (CV 5 plis)\nRetrait 1 famille à la fois + construction progressive"]
    P3A["Phase 3a\nValidation croisée OOF à 10 plis par match (8 172 rounds)\n+ poids optimaux du mélange calibrés sur train seul"]
    P3B["Phase 3b (jusqu'à 100 % du budget)\nSuper-Ensemble multi-architectures & multi-graines sur r_train\névalué sur r_val (737 rounds fixes)"]
    P1 --> P2 --> P3A --> P3B
```

### Phase 1 — Recherche d'architectures et d'hyperparamètres (`recherche_cv.parquet`)
- Découpe les **213 matchs de `train` (7 435 rounds)** en `PLIS_CV = 5` plis strictement groupés par match (`GroupKFold`). Les 20 matchs de `r_val` ne sont jamais utilisés pour choisir les hyperparamètres.
- Évalue d'abord un catalogue structuré de **24 configurations** (`GRU` 1 à 3 couches de 48 à 192, `LSTM` 1 à 2 couches de 64 à 128, `Transformer` causal 2 à 4 couches de 64 à 192 avec 4 ou 8 têtes, pertes `cross-entropy` et `MSE`, pondération `POIDS_SITE`, entrée directe ou couche dense), soit 120 modèles.
- Tant qu'il reste du budget dans les 55 % initiaux, génère et évalue de nouvelles mutations locales autour des 4 meilleures configurations trouvées.

### Phase 2 — Ablation des 9 familles de variables (`ablation_familles.parquet`)
Les 103 colonnes brutes (132 après one-hot) sont partitionnées en **9 familles** :
1. `socle_carte_temps` (`carte`, `seconde`, `temps_restant`) ;
2. `economie_debut` (types d'achat, argent et valeur d'équipement au départ, `log_ratio_equip`) ;
3. `vivants_materiel` (joueurs en vie, PV, armures, casques, kits, armes principales, AWP, équipement vivant) ;
4. `bombe` (bombe posée, temps depuis la pose, bombe au sol, distance au site, proximité T/CT, désamorçage) ;
5. `positions_mouvements` (orientations, présences et approches A/B, zone T, dispersion, vitesse, marche, rotation CT) ;
6. `grenades_utilitaires` (utilitaires restants, grenades lancées, aveuglements, fumées et feux actifs A/B) ;
7. `combats_kills` (premier kill, revenge, trades, kills et dégâts récents/cumulés, `calme_depuis`) ;
8. `historique_match` (écart de score, rounds manquants, momentum, préférence A, statistiques `_prec`) ;
9. `profils_inter_matchs` (`defaite_vs_eco_*`, `awper_comp_*`).

Avec la meilleure architecture de la Phase 1, la Phase 2 mesure sur les 5 plis par match (et sur plusieurs graines si le budget le permet) :
- la référence à 8 familles propres (124 colonnes) et l'ajout des colonnes suspectes (132 colonnes) ;
- le **retrait d'une famille à la fois** ($\Delta\text{MSE} > 0$ mesure l'information propre apportée par cette famille) ;
- la **construction progressive** famille par famille de 1 à 8.

### Phase 3 — Validation croisée 10 plis (8 172 rounds) et Super-Ensemble (`bilan_ensemble.json`)
- Sélectionne jusqu'à **4 configurations complémentaires** de la Phase 1 : le meilleur `GRU`, le meilleur `LSTM`, le meilleur `Transformer` causal et le suivant au classement général.
- **3a (`predictions_oof_10plis.parquet`)** : évalue ces 4 architectures par validation croisée à `PLIS_ENSEMBLE = 10` plis groupés par match sur **tous les rounds hors test (8 172 rounds)**, puis calcule les poids convexes optimaux du mélange (*blending*) **uniquement sur les rounds de `train`**.
- **3b (`predictions_validation.parquet`)** : entraîne de nouvelles graines de ces 4 architectures sur `r_train` jusqu'à atteindre `BUDGET_MINUTES`, et évalue leur moyenne pondérée (**Super-Ensemble**) sur les **737 rounds de `r_val`** — directement comparable à tous les essais précédents dans [visualisation.ipynb](visualisation.ipynb).

---

## 4. Choisir le bon réglage dans `gru.ipynb`

Dans la partie **2. Configuration** de [gru.ipynb](gru.ipynb) :

- **Session complète de ~30 min sur GPU** *(configuration actuelle par défaut)* :
  ```python
  MODE = 'campagne_gpu'
  BUDGET_MINUTES = 30
  PARALLELE_GPU = 8
  ```
- **Session longue (1 h à 2 h) ou sur données à `1 s`** :
  Augmenter `BUDGET_MINUTES = 90` (plus d'exploration en Phase 1, plus de graines en Phase 2 et un Super-Ensemble plus large en Phase 3), ou pointer `DONNEES` vers `temporel/sortie/1s/csv/tous_les_matchs.parquet` une fois exporté depuis la branche `pipeline`.
- **Essai rapide d'un seul modèle (~5 s)** :
  ```python
  MODE = 'essai_unique'
  ARCHITECTURE = 'GRU'      # ou 'LSTM', 'Transformer'
  ```

Dans [visualisation.ipynb](visualisation.ipynb), la partie **11. Campagne GPU** trace automatiquement les figures de la campagne, et mettre `PARTIE = 'oof'` en partie 2 permet d'afficher toutes les courbes, calibrations et matrices de confusion sur les **8 172 rounds Out-Of-Fold** au lieu des seuls 737 rounds de validation.
