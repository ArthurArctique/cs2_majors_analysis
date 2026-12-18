#### ST1.2 2026-2027 ####
# Script R du projet de ST1.2, UE gérée par le Pr. Yann Le Cunff
# Auteurs : Malek Bennabi, Alexis Le Dain, Arthur Le Dévéhat, Hugo Lefrançois
# Date : 18/12/2026
#########################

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

candidats <- c("par_match", "../par_match")
dossier_parquet <- candidats[dir.exists(candidats)][1]
if (is.na(dossier_parquet)) stop("Dossier par_match introuvable : lancer le script depuis le dossier de rendu")

old_wd <- setwd(dossier_parquet)
match_cs2_file_parquet <- list.files(
  pattern = "\\.parquet$",
  full.names = FALSE
)
match_cs2_file_parquet <- match_cs2_file_parquet[
  !is.na(match_cs2_file_parquet) & file.exists(match_cs2_file_parquet)
]

if (length(match_cs2_file_parquet) == 0) {
  setwd(old_wd)
  stop("Aucun fichier .parquet valide trouvé dans : ", dossier_parquet)
}

cs2_matches <- NULL
for(i in 1:length(match_cs2_file_parquet)) {
  tab <- read_parquet(match_cs2_file_parquet[i])
  cs2_matches <- rbind(cs2_matches, tab)
  tab <- NULL
}
setwd(old_wd)

#### Création des datasets d'étude ####

cs2_names <- cs2_matches[, c(1:2, 7:10)]
cs2_anonymous <- cs2_matches[, -c(2, 7:10)] %>% select(-any_of(c("T_gagne", "avant_pose"))) # Dataset anonymisé pour éviter les biais

# Recodage de la variable site
cs2_anonymous$site <- ifelse(
  is.na(cs2_anonymous$site), NA,
  ifelse(cs2_anonymous$site == 0, "Z",
         ifelse(cs2_anonymous$site == 1, "A",
                ifelse(cs2_anonymous$site == 2, "B", NA)))
)

#### Création des jeux de données train et test ####

set.seed(2026)
matchs_train <- sample(
  unique(cs2_matches$match),
  size = floor(0.75 * length(unique(cs2_matches$match))),
  replace = FALSE
)

cs2_train <- cs2_anonymous %>% filter(match %in% matchs_train) %>% select(-match) %>% na.omit()
cs2_test  <- cs2_anonymous %>% filter(!(match %in% matchs_train)) %>% select(-match) %>% na.omit()


#### One hot encoding des variables explicatives ####

library(tidymodels)

recette <- recipe(~ ., data = cs2_train) %>%
  update_role(vainqueur, site, new_role = "outcome") %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE)

recette_prep <- prep(recette)

cs2_train_encoded <- bake(recette_prep, new_data = cs2_train)
cs2_test_encoded <- bake(recette_prep, new_data = cs2_test)

#### Entraînement du réseau de neurones ####
# Ce réseau de neurones n'a jamais tourné jusqu'au bout : trop lourd pour nos ordinateurs. Il n'a donc pas de résultat.

library(neuralnet)

neural_net_cs2 <- neuralnet(
  vainqueur + site ~ .,
  data = cs2_train_encoded,
  hidden = 5,
  linear.output = FALSE
)

#### Partie Random Forest ####

#### 1. Chargement des librairies ####

library(arrow)
library(dplyr)
library(ranger)

#### 2. Chargement des fichiers Parquet ####

candidats <- c("par_match", "../par_match")
dossier_parquet <- candidats[dir.exists(candidats)][1]
if (is.na(dossier_parquet)) stop("Dossier par_match introuvable : lancer le script depuis le dossier de rendu")

old_wd <- setwd(dossier_parquet)
match_cs2_file_parquet <- list.files(
  pattern = "\\.parquet$",
  full.names = FALSE
)

# Exclure les dossiers et les fichiers vides
tailles <- file.size(match_cs2_file_parquet)
match_cs2_file_parquet <- match_cs2_file_parquet[
  !dir.exists(match_cs2_file_parquet) & !is.na(tailles) & tailles > 0
]

if (length(match_cs2_file_parquet) == 0) {
  setwd(old_wd)
  stop("Aucun fichier .parquet valide trouvé dans le répertoire : ", dossier_parquet)
}

cs2_matches <- lapply(match_cs2_file_parquet, read_parquet) %>%
  bind_rows()
setwd(old_wd)

#### 3. Anonymisation et nettoyage des colonnes ####

cs2_names <- cs2_matches[, c(1:2, 7:10)]
cs2_anonymous <- cs2_matches[, -c(2, 7:10)]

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
  select(-any_of(c("site", "T_gagne", "avant_pose"))) %>%
  na.omit() %>%
  mutate(vainqueur = droplevels(as.factor(vainqueur)))

# Dataset pour prédire 'site' (sans 'vainqueur' pour éviter la fuite de données)
cs2_site <- cs2_anonymous %>%
  filter(avant_pose == 1) %>%
  select(-any_of(c("vainqueur", "T_gagne", "avant_pose"))) %>%
  na.omit() %>%
  mutate(site = droplevels(as.factor(site)))

#### 5. Découpage Train / Test (75% / 25%) ####

set.seed(2026)
matchs_train <- sample(
  unique(cs2_matches$match),
  size = floor(0.75 * length(unique(cs2_matches$match))),
  replace = FALSE
)

# --- Modèle Vainqueur ---
train_v <- cs2_vainqueur %>% filter(match %in% matchs_train) %>% select(-match)
test_v  <- cs2_vainqueur %>% filter(!(match %in% matchs_train)) %>% select(-match)

# --- Modèle Site ---
train_s <- cs2_site %>% filter(match %in% matchs_train) %>% select(-match)
test_s  <- cs2_site %>% filter(!(match %in% matchs_train)) %>% select(-match)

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

#### Partie ACP ####

library(ade4)

cs2_acp <- cs2_anonymous %>% select(where(is.numeric), -T_gagne, -avant_pose) %>% na.omit()
acp <- dudi.pca(cs2_acp, scannf = FALSE, nf = 3)
inertie_pct <- 100 * acp$eig / sum(acp$eig)
print(inertie_pct[1:3])
print(cumsum(inertie_pct)[1:3])
barplot(inertie_pct[1:10], names.arg = 1:10, xlab = "Dimension", ylab = "Variance expliquée (%)", main = "ACP : variance expliquée par dimension")
