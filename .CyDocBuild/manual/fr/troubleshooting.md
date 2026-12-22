---
id: troubleshooting
title: Dépannage
description: Résoudre les problèmes de compilation, de chargement et de simulation.
section: Guide utilisateur
order: 9
sourceRevision: 2
parent: getting-started
---

## Résoudre un problème {#symptoms}

| Symptôme | Vérification et correction |
| --- | --- |
| CMake ne trouve pas CyNNL | Placer CyNNL ≥ 0.4.2 dans `../CyNNL`, passer `-DCYNNL_DIR=...` ou utiliser un paquet installé avec `-DCYNFS_USE_INSTALLED_CYNNL=ON`. |
| SDK ou périphérique Vulkan absent | Choisir `cpu-release` ou `-DCYNFS_ENABLE_VULKAN=OFF`. La bibliothèque CPU ne demande ni Vulkan ni Slang. |
| `slangc` absent | Définir `CYNNL_SLANGC_PATH` vers un compilateur existant ou configurer la résolution du SDK indiquée dans le guide de compilation. |
| Modification d’en-tête ignorée par MSVC/Ninja | Définir `VSLANG=1033` avant configuration et compilation. Reconfigurer dans un nouveau dossier si des objets périmés subsistent. |
| Création d’une session neuronale impossible | Vérifier le résultat du chargement et la présence du modèle de pression ou latent requis par le mode choisi. Conserver le modèle vivant. |
| `ChecksumMismatch` au chargement | Obtenir ou enregistrer un fichier `.cynfs` valide ; ne pas modifier le binaire et ne pas contourner les CRC. |
| Un réglage renvoie `InvalidArgument` | Le message nomme la valeur : nombre NaN ou infini, plus de 8 sources ou de 8 obstacles, masque plus petit que la grille. La valeur précédente reste utilisée. |
| `step()` renvoie `OutOfRange` | L’état n’est plus fini, ou PCG a divergé. Appeler `reset()` et chercher une vitesse, une flottabilité ou un `dt` extrême. |
| PCG refusé sur GPU | Utiliser Jacobi, Gauss-Seidel rouge-noir ou la pression neuronale. PCG fonctionne uniquement sur CPU. |
| Pression neuronale lente ou mémoire élevée | Préférer `Batch` pour le débit. Sa mémoire de caractéristiques augmente avec le nombre de cellules ; `Inline` consomme moins de mémoire temporaire mais est plus lent sur la RTX 3090 de référence. |
| Fumée instable ou perte de masse | Vérifier les limites, sources, résidu et nombre de passes d’affinage. L’advection ne conserve pas exactement la masse. Une prédiction neuronale demande 2 à 4 passes de Jacobi. |
| Mouvement latent inadapté | Employer des scènes d’entraînement proches des commandes souhaitées, puis augmenter résolution ou dimension latente dans les limites prévues. Ce mode reste une approximation. |

Consulter les [limites connues](doc:overview#limitations) et les [mesures des solveurs](doc:results#measurements) pour choisir un budget de qualité.
