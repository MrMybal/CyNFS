---
id: training
title: Entraîner les modèles
description: Générer les données de référence et entraîner sur CPU ou Vulkan.
section: Guide utilisateur
order: 4
sourceRevision: 1
parent: overview
---

## Entraîner un modèle {#train}

```text
cynfs-train --backend auto|gpu|cpu   --mode pressure|latent|both   --preset tiny|balanced
            --grid N --scenes plume,obstacle,plume-obstacle --sim-steps N --sample-every N
            --steps N --batch N --lr F --lambda F --polish N
            --latent-grid N --latent-dim K --latent-frames N --latent-steps N
            --in FILE --out FILE
```

Les scènes sont simulées avec PCG. Tous les `sample-every` pas, l’outil enregistre un problème de projection : divergence `d`, cellules solides, stencil et pression de référence PCG.

Pour chaque cellule, avec `n_f` cellules fluides, la sortie `q` du réseau et la cible normalisée `q_GT = p_PCG / (s K)` :

```text
r    = d / s + K · A q
L    = w_L2 / n_f · Σ (q − q_GT)² + λ / n_f · Σ r²
∂L/∂q = 2 w_L2 / n_f · (q − q_GT) + 2 λ K / n_f · Aᵀ r
```

`r` représente la divergence normalisée restante après projection. La matrice A est symétrique. Le gradient est transmis à CyNNL comme gradient de perte externe. Les cellules du lot sont choisies par `batchCell(seed, i, N)`, avec le même hachage PCG sur CPU et GPU.

- **CPU** : `CpuNetwork` réalise la propagation avant et arrière avec le gradient externe.
- **GPU** : entraînement Split Forward/Backward. Pour un échantillon, calcul des caractéristiques et inférence de la grille entière, puis deux passes de perte/gradient (`A q`, ensuite `Aᵀ r` et sommes partielles), rassemblement des lignes du lot, `recordTrainForward` puis `recordTrainBackward(gradScale = N/B)`.

Mesures de référence sur RTX 3090 : environ 0,4 s pour 1 500 étapes à 32³, contre environ 10 s sur CPU. Avec les mêmes poids initiaux et les mêmes lots, la première perte CPU/GPU concorde à 2 % près. Ces mesures dépendent de la machine.

Pour le modèle latent, l’outil calcule la PCA des images simulées, puis entraîne le réseau sur les paires latentes consécutives avec une perte L2. Le rapport donne l’erreur de reconstruction PCA et l’erreur relative de densité d’une évolution autonome sur la première scène d’entraînement. Utiliser `--in` pour charger un modèle existant et `--out` pour enregistrer le résultat.
