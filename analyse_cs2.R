#### ST1.2 2026-2027 ####
# Script R du projet de ST1.2, UE gérée par le Pr.Yann Le Cunff
# Auteurs : Malek Bennabi, Alexis Le Dain, Arthur Le Dévéhat, Hugo Lefrançois
# Date : 17/12/2026
########################

#### Liste des librairies installées ####

library(arrow)
library(ade4)
library(viridis)
library(arrow)
library(dplyr)
library(tidyr)
library(FactoMineR)
library(factoextra)
library(corrplot)
library(ggplot2)

#### Création du dataset global ####

work_dir <- "C:/Users/User/OneDrive/Documenten/Master_Bioinformatique_Rennes/Master_1/Projets/Semestre_1/ST1_plus_ou_moins/cs2_majors_analysis/par_match"
setwd(work_dir)

match_cs2_file_parquet <- match_cs2_file_parquet <- list.files()
match_cs2_file_parquet <- match_cs2_file_parquet[file.exists(match_cs2_file_parquet)]

cs2_matches <- NULL
for(i in 1:length(match_cs2_file_parquet)) {
  tab <- read_parquet(match_cs2_file_parquet[i], header = T)
  cs2_matches <- rbind(cs2_matches, tab)
  tab <- NULL
}

#### Création des datasets d'étude ####

cs2_names <- cs2_matches[, c(1:2, 7:10)]
cs2_anonymous <- cs2_matches[, -c(1:2, 7:10)] # Dataset anonymisé pour éviter les biais

# Recodage de la variable site
cs2_anonymous$site <- ifelse(
  is.na(cs2_anonymous$site), NA,
  ifelse(cs2_anonymous$site == 0, "Z",
         ifelse(cs2_anonymous$site == 1, "A",
                ifelse(cs2_anonymous$site == 2, "B", NA)))
)

#### Création des jeux de données train et test ####

set.seed(2026)

ids_train <- sample(
  1:nrow(cs2_anonymous),
  size = 0.75 * nrow(cs2_anonymous),
  replace = FALSE
)

cs2_train <- na.omit(cs2_anonymous[ids_train, ])
cs2_test <- na.omit(cs2_anonymous[-ids_train, ])


#### One hot encoding des variables explicatives ####

library(tidymodels)

recette <- recipe(~ ., data = cs2_train) %>%
  update_role(vainqueur, site, new_role = "outcome") %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE)

recette_prep <- prep(recette)

cs2_train_encoded <- bake(recette_prep, new_data = cs2_train)
cs2_test_encoded <- bake(recette_prep, new_data = cs2_test)

#### Entraînement du réseau de neurones ####

library(neuralnet)

neural_net_cs2 <- neuralnet(
  vainqueur + site ~ .,
  data = cs2_train_encoded,
  hidden = 5,
  linear.output = FALSE
)

# Faire une branche "Modèle R" sur le github, et y mettre le script R
# Attention : IL ne faur surtout pas que les données soient dans le github
# Tout ça en ligne de commande

#### Partie Random Forest ####

#### ST1.2 2026-2027 - Modèle Random Forest (ranger) ####
# Projet ST1.2, UE gérée par le Pr. Yann Le Cunff
# Auteurs : Malek Bennabi, Alexis Le Dain, Arthur Le Dévéhat, Hugo Lefrançois
# Date : 18/12/2026
#########################################################

#### 1. Chargement des librairies ####

library(arrow)
library(dplyr)
library(ranger)

#### 2. Chargement des fichiers Parquet ####

# setwd(work_dir)

match_cs2_file_parquet <- list.files(
  pattern = "\\.parquet$",
  full.names = TRUE
)

# Exclure les dossiers et les fichiers vides
match_cs2_file_parquet <- match_cs2_file_parquet[
  !dir.exists(match_cs2_file_parquet) & file.size(match_cs2_file_parquet) > 0
]

if (length(match_cs2_file_parquet) == 0) {
  stop("Aucun fichier .parquet valide trouvé dans le répertoire : ", getwd())
}

cs2_matches <- lapply(match_cs2_file_parquet, read_parquet) %>%
  bind_rows()

#### 3. Anonymisation et nettoyage des colonnes ####

cs2_names <- cs2_matches[, c(1:2, 7:10)]
cs2_anonymous <- cs2_matches[, -c(1:2, 7:10)]

# Identification et suppression des colonnes binaires / listes (non supportées par ranger)
cols_binaires <- names(cs2_anonymous)[sapply(cs2_anonymous, function(x) {
  inherits(x, c("arrow_binary", "blob", "vctrs_list_of", "list"))
})]

if (length(cols_binaires) > 0) {
  message("Colonnes binaires supprimées : ", paste(cols_binaires, collapse = ", "))
  cs2_anonymous <- cs2_anonymous %>% select(-all_of(cols_binaires))
}

# Recodage de la variable site en facteur
cs2_anonymous$site <- factor(
  cs2_anonymous$site,
  levels = c(0, 1, 2),
  labels = c("Z", "A", "B")
)

# Conversion des variables texte en facteurs (requis par ranger)
cs2_anonymous <- cs2_anonymous %>%
  mutate(across(where(is.character), as.factor))

# Vérification rapide des classes avant filtrage
print(table(cs2_anonymous$vainqueur, useNA = "ifany"))
print(table(cs2_anonymous$site, useNA = "ifany"))

#### 4. Préparation de deux datasets séparés (évite de perdre les lignes CT/T) ####

# Dataset pour prédire 'vainqueur' (sans 'site' qui contient souvent des NA)
cs2_vainqueur <- cs2_anonymous %>%
  select(-any_of("site")) %>%
  na.omit() %>%
  mutate(vainqueur = droplevels(as.factor(vainqueur)))

# Dataset pour prédire 'site' (sans 'vainqueur' pour éviter la fuite de données)
cs2_site <- cs2_anonymous %>%
  select(-any_of("vainqueur")) %>%
  na.omit() %>%
  mutate(site = droplevels(as.factor(site)))

#### 5. Découpage Train / Test (75% / 25%) ####

set.seed(2026)

# --- Modèle Vainqueur ---
# (Pour les intervalles 5s, remplacez par un split sur unique(cs2_matches$match_id))
ids_train_v <- sample(
  seq_len(nrow(cs2_vainqueur)),
  size = floor(0.75 * nrow(cs2_vainqueur)),
  replace = FALSE
)
train_v <- cs2_vainqueur[ids_train_v, ]
test_v  <- cs2_vainqueur[-ids_train_v, ]

# --- Modèle Site ---
ids_train_s <- sample(
  seq_len(nrow(cs2_site)),
  size = floor(0.75 * nrow(cs2_site)),
  replace = FALSE
)
train_s <- cs2_site[ids_train_s, ]
test_s  <- cs2_site[-ids_train_s, ]

#### 6. Entraînement des deux Random Forests ####

rf_vainqueur <- ranger(
  vainqueur ~ .,
  data = train_v,
  num.trees = 500,
  importance = "impurity"
)

rf_site <- ranger(
  site ~ .,
  data = train_s,
  num.trees = 500,
  importance = "impurity"
)

#### 7. Prédictions et évaluation ####

pred_v <- predict(rf_vainqueur, data = test_v)$predictions
pred_s <- predict(rf_site, data = test_s)$predictions

cat("\n=== Matrice de confusion : Vainqueur ===\n")
print(table(Reel = test_v$vainqueur, Predit = pred_v))
cat("Accuracy Vainqueur :", round(mean(pred_v == test_v$vainqueur) * 100, 2), "%\n")

cat("\n=== Matrice de confusion : Site ===\n")
print(table(Reel = test_s$site, Predit = pred_s))
cat("Accuracy Site :", round(mean(pred_s == test_s$site) * 100, 2), "%\n")

#### 8. Top 10 des variables les plus importantes ####

cat("\n=== Importance des variables : Vainqueur ===\n")
print(head(sort(rf_vainqueur$variable.importance, decreasing = TRUE), 10))

cat("\n=== Importance des variables : Site ===\n")
print(head(sort(rf_site$variable.importance, decreasing = TRUE), 10))
