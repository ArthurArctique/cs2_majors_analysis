# Modèles en Python

Prédire qui gagne un round de CS2 et où la bombe est posée. Un dossier par modèle, chacun avec son README :

| Dossier | Modèle | Données |
|---|---|---|
| [gru_temporel](gru_temporel) | Le GRU. [Son README](gru_temporel/README.md) l'explique pas à pas, [gru.ipynb](gru_temporel/gru.ipynb) le lance : on n'y change que les réglages. | temporelles : une ligne toutes les 5 s |
| [tabular_resnet_rounds_cs2](tabular_resnet_rounds_cs2) | Un ResNet tabulaire, expliqué dans [son README](tabular_resnet_rounds_cs2/README.md). | un round = une ligne |

Les données viennent des pipelines de la branche [pipeline](https://github.com/ArthurArctique/cs2_majors_analysis/tree/pipeline). Git ne les suit pas : `demos/`, `temporel/sortie/` et `un_round_une_ligne/sortie/` restent sur l'ordinateur quand on change de branche.
