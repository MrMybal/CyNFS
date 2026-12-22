---
id: pressure
title: Projection de pression neuronale
description: Comprendre le pipeline eulérien et choisir un chemin d’inférence.
section: Guide utilisateur
order: 2
sourceRevision: 2
parent: overview
---

## Pipeline {#pipeline}

`recordStep` enregistre les cinq étapes suivantes, également accessibles séparément :

1. **Début** : rastériser les obstacles analytiques (sphère, cylindre selon Z, boîte ; vitesses de translation et de rotation) et le masque d’obstacles hôte en identifiants solides et stencil de Poisson. Calculer le confinement de vorticité depuis la vitesse initiale, injecter les sources (maximum de densité/température et vitesse imposée), puis la flottabilité `dt · 0.5 (F_a + F_b)` aux faces.
2. **Advection** : MacCormack avec correction de type BFECC, bornée au minimum/maximum des huit sommets d’origine, puis dissipation ; ou schéma semi-lagrangien. Remontée RK2 avec la vitesse du début de pas. Appliquer les parois, faces ouvertes, entrées et vitesses de faces solides.
3. **Préparation de la projection** : calculer la divergence `d` de `u*`, ses statistiques et `max |d|` par opération atomique GPU.
4. **Résolution** : résoudre `A p = −d`. La pression est cinématique et inclut le pas de temps : `u = u* − ∇p`. Conditions de Neumann aux parois et aux solides ; cellules fantômes de Dirichlet aux faces ouvertes.
5. **Projection** : soustraire le gradient aux faces fluides, réappliquer les conditions aux limites et calculer la divergence finale.

La prédiction de pression utilise :

- Une **pyramide** : niveau 0 = `d / s`, avec `s = max |d|`, et indicateur solide. Chaque niveau supérieur est la moyenne des enfants existants ; au maximum six niveaux.
- Des **caractéristiques** de taille `8 L + 4`, soit 36 pour L = 4 : sept échantillons trilinéaires par niveau (centre et ±1 selon chaque axe), L fractions solides, proximité des faces ouvertes `d/(d+16)` et trois proximités de paroi `d/(d+8)`.
- Un **MLP CyNNL** Tiny 2×16 ou Balanced 2×32, ReLU et encodage Identity. Sa sortie `q` devient `p = q · s · K`, où K est enregistré dans le modèle.
- Un **affinage** de deux à quatre passes de Jacobi amorti, initialisées avec la prédiction.

Les solveurs de comparaison sont PCG préconditionné par Jacobi sur CPU (référence d’entraînement), Jacobi amorti et Gauss-Seidel rouge-noir sur CPU et GPU.

Une poche d’air sans face ouverte (une pièce fermée) n’a de solution que si la moyenne de sa divergence est nulle. PCG retire cette moyenne poche par poche : les cellules d’une poche dont le volume change gardent donc une petite divergence uniforme. Si PCG diverge malgré tout, `solvePressure()` et `step()` renvoient `OutOfRange`.

## Chemins d’inférence GPU {#inference}

Configurer `VkNfsSessionCreateInfo::neuralPath` :

- `Batch` est le choix par défaut de `Auto`. Un noyau écrit les lignes de caractéristiques avec 64 cellules par groupe, transposées en mémoire partagée pour regrouper les accès. `VkNetwork::recordInfer` sélectionne CoopVec, CoopMat ou FP16 selon le périphérique, puis un noyau applique `p = q · s · K`. Mémoire temporaire : `cells × F × 4` octets.
- `Inline` appelle `cynnlEvalInline` dans un unique noyau FP16, sans tampon temporaire de caractéristiques. Sur RTX 3090, les tableaux locaux débordent et ce chemin est 3 à 4,5 fois plus lent. Il reste utile pour les hôtes contraints en mémoire et les comparaisons de précision.

Les deux chemins concordent avec `CpuPressurePredictor` en émulation FP16 à environ 1e-3 relatif.
