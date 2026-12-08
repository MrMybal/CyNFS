---
id: overview
title: Vue d’ensemble
description: Choisir un mode de simulation et comprendre ses limites.
section: Guide utilisateur
order: 0
sourceRevision: 1
---

## Choisir un mode de simulation {#modes}

CyNFS 0.1.0 est une bibliothèque C++20 autonome pour simuler de la fumée et des gaz en 3D sur une grille eulérienne. Elle utilise [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL), propose une référence CPU et un moteur optionnel Slang / Vulkan 1.3/1.4. Python, PyTorch et CUDA ne sont pas nécessaires.

| Mode | Fonctionnement | Coût de référence sur RTX 3090, 128³ |
| --- | --- | --- |
| `NeuralPressureProjection` | Simulation eulérienne complète : grille MAC, advection MacCormack, flottabilité, confinement de vorticité et obstacles. Un petit MLP prédit la pression depuis une pyramide de divergence, puis 2 à 4 passes de Jacobi affinent le résultat. | Pression : 1,85 ms ; Jacobi-60 : 2,55 ms |
| `NeuralLatentFluid` | État latent PCA `z`, de dimension K ≤ 56, avancé par un MLP CyNNL, décodé puis interpolé vers la grille de sortie. | 0,28 ms par pas |

`CpuNfsSession` reprend les mêmes formules sur CPU. La configuration `-DCYNFS_ENABLE_VULKAN=OFF` ne dépend pas de Vulkan. Les arrondis CPU et GPU peuvent différer.

[Compiler et démarrer](doc:getting-started#build), puis [intégrer dans un moteur](doc:integration#host).

## Cibles {#targets}

| Cible | Contenu |
| --- | --- |
| `cynfs::core` (`cynfs_core`) | Grille MAC, scènes, solveurs CPU MacCormack, PCG, Jacobi et Gauss-Seidel rouge-noir ; pyramide et caractéristiques ; prédicteur de pression ; PCA ; perte physique ; format `.cynfs` ; coupes PPM ; `CpuNfsSession`. Sans Vulkan. |
| `cynfs::train` (`cynfs_train`) | Génération des données de référence PCG, entraînement de pression CPU/GPU et entraînement latent. |
| `cynfs-train` | Outil d’entraînement : `--backend auto|gpu|cpu`, `--mode pressure|latent|both`, `--preset tiny|balanced`. |
| `cynfs::vk` (`cynfs_vk`) | `VkNfsSession`, 21 noyaux Slang de calcul et module public `shaders/public/cynfs.slang`. |
| `cynfs-tests-cpu`, `cynfs-tests-vulkan` | Exécutables de validation CPU et Vulkan. |
| `cynfs-bench` | Mesures de temps et de résidu, coupes PPM et tableau Markdown. |

## Limites connues {#limitations}

- La prédiction suivie de quatre passes de Jacobi améliore quatre passes seules, mais ne dépasse pas un solveur convergé. Sur une petite grille, Jacobi-60 reste souvent préférable.
- L’advection semi-lagrangienne et MacCormack ne conserve pas exactement la masse. Une fumée sous un plafond fermé perd progressivement de la densité ; une projection moins précise accentue cet effet.
- PCG est disponible sur CPU uniquement et sert de référence pour l’entraînement. `VkNfsSession::setSolver(Pcg)` est refusé.
- L’inférence `Inline` est lente sur les pilotes mesurés à cause des débordements de tableaux locaux. `Batch` utilise `cells × (8L+4) × 4` octets temporaires, soit environ 300 Mo à 128³ avec L = 4.
- L’entraînement intégré couvre une colonne de fumée ascendante, un obstacle mobile et une colonne autour d’un obstacle. Un autre régime d’écoulement, de fortes entrées ou des obstacles fins demandent des données adaptées.
- Le mode latent reproduit uniquement une dynamique proche des scènes apprises, avec les détails de sa grille latente. Ses obstacles sont représentés par les commandes, pas par un solveur d’obstacles indépendant.
- Cellules cubiques uniformes, fumée et gaz uniquement, sans surface libre ; un seul GPU.

## Licence {#license}

CyNFS et CyNNL sont sous licence MIT ; conserver leurs copyrights. La compilation Vulkan utilise aussi Vulkan-Headers, volk et le compilateur Slang ; les tests utilisent doctest. Le manuel utilise CyDoc 0.2.0, dont les notices figurent dans `DocData/assets/licenses/`. Le README du dépôt fournit l’index des licences des composants et LICENSE contient celle de CyNFS.
