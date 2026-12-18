# Modèles pré-round (« 1 round = 1 ligne ») : Tabulaires (`MLP`, `ResNet`) vs Séquentiels sur la carte (`GRU`, `Transformer`)

Prédire **avant le début de chaque round** (à la fin de la phase d'achat, à partir de `un_round_une_ligne/sortie/tous_les_rounds.parquet`) :
1. **le camp qui va gagner le round** (`CT` ou `T`) ;
2. **l'issue du site de pose** (`pas de pose`, `A` ou `B`, ainsi que le choix `A` contre `B` sur les rounds où la bombe est posée).

Dans ce dossier :
- ce `README.md` : la problématique pré-round, les 4 architectures comparées, les 7 familles de variables et le fonctionnement de la campagne GPU ;
- [rounds.ipynb](rounds.ipynb) : le notebook d'entraînement (`MODE = 'campagne_gpu'` réglé sur ~20 min par défaut, ou `MODE = 'essai_unique'` en ~1 s). On n'y modifie que la partie 2 (`Configuration`), puis *Run All* ;
- [visualisation_rounds.ipynb](visualisation_rounds.ipynb) : tous les graphiques des essais enregistrés dans `modeles_rounds/sortie/` (courbes d'apprentissage, performances par situation d'achat et numéro de round, calibration, matrices de confusion vainqueur et site, cartes entières en exemple, résultats par carte et bilan de la campagne GPU).

---

## 1. La question scientifique : réseau tabulaire ou mémoire des rounds précédents ?

Sur les données temporelles ([../gru_temporel](../gru_temporel)), une séquence était un round lu toutes les 5 s. Ici, **une ligne est un round entier**, décrit uniquement par ce qui est connu **avant la seconde 0** (achats, argent, armes, grenades en main, score et statistiques `_prec` des rounds précédents) : 10 215 rounds répartis sur **469 cartes** (233 matchs des six Majors).

Deux familles d'approches s'affrontent donc naturellement :

```mermaid
flowchart LR
    subgraph Tab["Approche tabulaire (chaque round seul)"]
        R["Round r\n(90 entrées)"] --> MLP["MLP ou Tabular ResNet"] --> P1["P(T gagne), P(site)"]
    end
    subgraph Seq["Approche séquentielle sur la carte (mémoire inter-rounds)"]
        R1["Round 1"] --> S1["GRU ou Transformer causal"]
        S1 -->|"mémoire de la carte"| S2["GRU ou Transformer causal"]
        R2["Round 2 ... r"] --> S2 --> P2["P(T gagne), P(site) au round r"]
    end
```

1. **`'MLP'`** *(Perceptron multicouche)* et **`'ResNet'`** *(Tabular ResNet à connexions résiduelles)* : traitent chaque round indépendamment. Les rounds précédents n'y entrent que par les résumés déjà calculés dans le tableau (`ecart_score`, `momentum_T`, `preference_A_T` et colonnes en `_prec`).
2. **`'GRU'`** et **`'Transformer'` causal** *(séquentiels à l'échelle de la carte)* : lisent les rounds d'une même carte dans l'ordre ($r = 1, 2, \dots, R$, de 14 à 53 rounds par carte) sans jamais regarder les rounds suivants ($r' > r$). Ils testent si conserver en mémoire la dynamique exacte de la carte bat un modèle purement tabulaire.

---

## 2. Découpage sans fuite et réponses sans modèle à battre

- **Découpage groupé par match (`TEST_PAR_MATCH = True` par défaut)** :
  - `test` : 20 % des **matchs entiers** (47 matchs, graine fixe 42), ou un Major (`'singapour_2026'`) — gardé scellé jusqu'à la fin ;
  - `validation` : 20 **matchs entiers** hors test (graine fixe 42) ;
  - `train` : les 166 autres matchs (découpés en `PLIS_CV = 5` plis par match pendant la campagne).
  - Aucune des 469 cartes n'est jamais coupée entre `train`, `validation` et `test`.
- **Réponses sans modèle à battre** (avant que le round ne commence, tout le monde a 5 joueurs en vie) :
  - **Vainqueur** :
    - *« Toujours CT »* : ~52,0 % ;
    - *Règle économique simple* — **« le camp dont la valeur d'équipement au départ est la plus élevée gagne (`valeur_equip_T > valeur_equip_CT`, CT si égalité) »** : déjà **~62,7 %** de bonnes réponses sans aucun modèle ! C'est la vraie référence à battre.
  - **Site** :
    - Sur les **3 classes** (`pas de pose`, `A`, `B`) : *« toujours pas de pose »* (~47,3 %) ;
    - Sur **`A` contre `B`** (parmi les rounds où la bombe finit par être posée) : *« toujours A »* (~51,8 %). Prédire A vs B avant même que les joueurs ne bougent est intrinsèquement difficile : seules la carte, la composition d'armement (AWP) et les habitudes de l'équipe (`preference_A_T`, `zone_T_prec`) donnent un signal.

---

## 3. Les 7 familles de variables pré-round (76 colonnes brutes → 95 après one-hot)

| Famille | Colonnes brutes | Contenu |
|---|---|---|
| `socle_carte_score` | 5 (14 one-hot) | `carte` (one-hot), `round`, `ecart_score`, `momentum_T`, `preference_A_T` |
| `economie_achats` | 11 (21 one-hot) | `type_achat_T/CT` (one-hot), dépenses, argent restant, équipement de début, valeur d'équipement, `log_ratio_equip` |
| `equipement_armes` | 9 | Armures, casques, kits de désamorçage CT, armes principales, AWP en main |
| `grenades_achetees` | 8 | Flashs, smokes, HE et molotovs achetées / en main au début du round |
| `combats_rounds_prec` | 13 | `adr_*_prec`, `rating_awp_*_prec`, gains, PV avant fin, `zone_T_prec`, ouvertures `entry_*_prec` et `entry_vengee_*_prec` |
| `utilitaires_rounds_prec` | 26 | Grenades lancées, aveuglements, durées et taux de grenades ratées aux rounds précédents |
| `profils_inter_matchs` | 4 *(écartées par défaut)* | `defaite_vs_eco_T/CT` et `awper_comp_T/CT` (issues des autres matchs des équipes) |

Les identifiants (`match`, `major`, `equipe_T`, `equipe_CT`, `awper_T`, `awper_CT`) ne sont jamais passés au modèle. Par défaut, `RETIRER` écarte les 4 colonnes `profils_inter_matchs` ainsi que `entry_CT_prec` (colinéaire à $r = -0{,}999$ avec `entry_T_prec`), laissant **90 entrées standardisées** par round.

---

## 4. Fonctionnement du mode `campagne_gpu` dans [rounds.ipynb](rounds.ipynb)

Avec `MODE = 'campagne_gpu'` et `BUDGET_MINUTES = 20` (sur 8 flux CUDA parallèles, avec affichage de la progression à chaque vague et respect strict de l'horloge) :

1. **Phase 1 (~45 % du budget) — Tuning en validation croisée à 5 plis par match sur `train`** :
   - Évalue un catalogue de **24 configurations** (6 `MLP`, 6 `ResNet` tabulaires, 6 `GRU` sur carte, 6 `Transformer` causaux sur carte), puis explore par mutations guidées autour des 4 meilleures configurations tant qu'il reste du budget en Phase 1.
2. **Phase 2 (~25 % du budget) — Ablation des 7 familles de variables** :
   - Mesure le retrait d'une famille à la fois (*Leave-One-Family-Out*), l'ajout des colonnes inter-matchs et la construction progressive famille par famille (sur plusieurs graines si le temps le permet).
3. **Phase 3 (~30 % du budget) — Validation croisée OOF à 10 plis + Super-Ensemble hybride** :
   - Prend la meilleure configuration de **chacune des 4 architectures** (`MLP` + `ResNet` + `GRU` + `Transformer` causal), calcule le score **Out-Of-Fold à 10 plis** sur tous les matchs hors test, apprend sur `train` seul les poids optimaux du vote pondéré (*blending*), puis entraîne plusieurs graines sur `train` pour former le **Super-Ensemble** évalué sur `validation`.

Tous les résultats sont enregistrés dans `modeles_rounds/sortie/<ESSAI>/` et visualisés dans [visualisation_rounds.ipynb](visualisation_rounds.ipynb) (y compris en mode `PARTIE = 'oof'`). Pour lancer un seul modèle rapide en ~1 s, passer `MODE = 'essai_unique'` et choisir `ARCHITECTURE = 'MLP'`, `'ResNet'`, `'GRU'` ou `'Transformer'`.
