# Tabular ResNet — Classification de rounds CS2

Pipeline PyTorch complet (avec Entity Embeddings, gestion des `NA` structurels, validation croisée anti-leakage groupée par `(major, match)`, sérialisation Hugging Face `safetensors` + `config.json`, et baseline LightGBM sur les mêmes folds).

## Installation minimale

```bash
pip install torch polars pyarrow scikit-learn safetensors lightgbm matplotlib seaborn pandas numpy tqdm
```

*(Optionnel : `pip install catboost` si vous souhaitez utiliser `--gbdt_backend catboost`.)*

## Commandes de lancement

### 1. Prédiction du site de pose (`site` : A vs B)
```bash
python train.py --task site --out_dir outputs/site
```
- Exclut automatiquement `site == 0` (4 828 rounds sans pose).
- Remappe `site == 1` → `1` (Site A) et `site == 2` → `0` (Site B).

### 2. Prédiction du vainqueur sans pose (`no_plant_winner` : CT vs T)
```bash
python train.py --task no_plant_winner --out_dir outputs/no_plant_winner
```
- Filtre `site == 0` (`CT`: 4 032, `T`: 796).
- Active automatiquement `pos_weight` sur `BCEWithLogitsLoss` (`--pos_weight_mode auto`).

### 3. Prédiction pré-round sur tous les rounds (`all_rounds_winner`)
```bash
python train.py --task all_rounds_winner --out_dir outputs/all_rounds_winner
```

### Options utiles (ablations & validation temporelle)
```bash
# Validation temporelle par Major (retire automatiquement 'major' des features)
python train.py --task site --cv_mode temporal_major --out_dir outputs/site_temporal

# Exclure prolongations (>24), rounds d'ouverture (==1), ou filtrer une carte
python train.py --task site --exclude_ot --exclude_round1 --map de_mirage

# Exclure des colonnes suspectes/agrégées
python train.py --task no_plant_winner --exclude_cols defaite_vs_eco_T defaite_vs_eco_CT
```

## Exécution sur GenOuest (SLURM)

Transférez le dossier `tabular_resnet_rounds_cs2/` et `tous_les_rounds.parquet` sur GenOuest, adaptez l'activation de votre environnement Python dans `run_genouest.slurm`, puis soumettez le job :

```bash
sbatch run_genouest.slurm tous_les_rounds.parquet
```

Tous les graphiques (`loss_curves`, `confusion_matrix`, `calibration_curve`, `roc_pr_curves`, `feature_importance_permutation`) sont exportés automatiquement en **PNG** et en **SVG**.

## Inférence sur un nouveau `.parquet`

```bash
python predict.py --input_path nouveaux_rounds.parquet --checkpoints_dir outputs/site/checkpoints --output_path predictions_site.parquet
```

## Bonus : Extension séquentielle inter-rounds (GRU / Transformer causal)

L'encodeur `TabularResNet` (jusqu'à la couche précédant `self.head`) produit un vecteur latent $h_r \in \mathbb{R}^{128}$ par round $r$. Pour modéliser la dynamique complète d'une carte `(major, match, carte)` :
1. Trier les rounds par `round` croissant au sein de chaque `(major, match, carte)`.
2. Passer chaque round $r$ dans le backbone `TabularResNet` pour obtenir la séquence $(h_1, \dots, h_R)$.
3. Appliquer un `nn.GRU` unidirectionnel ou un `nn.TransformerEncoder` muni d'un masque triangulaire causal (`torch.nn.Transformer.generate_square_subsequent_mask(R)`), puis projeter chaque pas de temps vers la tête binaire.
4. Conserver exactement la même validation `StratifiedGroupKFold` par `(major, match)` afin qu'aucune carte ne soit coupée entre train et validation.
