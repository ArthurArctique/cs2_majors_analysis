# Modèles en Python

Prédire qui gagne un round de CS2 et où la bombe est posée. Un dossier par modèle, chacun avec son README :

| Dossier | Modèle | Données |
|---|---|---|
| [gru_temporel](gru_temporel) | Modèles temporels causaux (`GRU`, `LSTM`, `Transformer` + campagne GPU). [Son README](gru_temporel/README.md) et [MODELE_RETENU_ET_CAMPAGNE.md](gru_temporel/MODELE_RETENU_ET_CAMPAGNE.md) expliquent tout ; [gru.ipynb](gru_temporel/gru.ipynb) lance l'entraînement. | temporelles : une ligne toutes les 5 s |
| [modeles_rounds](modeles_rounds) | Modèles pré-round tabulaires (`MLP`, `ResNet`) et séquentiels sur la carte (`GRU`, `Transformer` + campagne GPU), expliqués dans [son README](modeles_rounds/README.md) et lancés par [rounds.ipynb](modeles_rounds/rounds.ipynb). | un round = une ligne |
| [tabular_resnet_rounds_cs2](tabular_resnet_rounds_cs2) | Un ResNet tabulaire, expliqué dans [son README](tabular_resnet_rounds_cs2/README.md). | un round = une ligne |

Les données viennent des pipelines de la branche [pipeline](https://github.com/ArthurArctique/cs2_majors_analysis/tree/pipeline). Git ne les suit pas : `demos/`, `temporel/sortie/` et `un_round_une_ligne/sortie/` restent sur l'ordinateur quand on change de branche.
