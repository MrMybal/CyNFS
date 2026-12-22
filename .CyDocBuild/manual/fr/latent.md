---
id: latent
title: Fluide latent neuronal
description: Utiliser une dynamique réduite pour les volumes de fumée d’arrière-plan.
section: Guide utilisateur
order: 3
sourceRevision: 2
parent: overview
---

## Dynamique réduite {#dynamics}

L’encodeur et le décodeur sont une PCA des états compactés `x = [density, u, v, w]` sur une petite grille latente, 16³ par défaut. Le modèle conserve la moyenne et une base K×S, avec K ≤ 56.

Le réseau d’évolution CyNNL apprend `Δz = f(z_norm, controls)`. Les six commandes représentent l’entrée de fluide, le vent X/Z et la position d’obstacle. L’état `z` est borné à l’intervalle observé, augmenté d’une marge, pour limiter la dérive lors d’une longue simulation.

Le modèle enregistre le temps simulé d’une transition (`LatentModelInfo::transitionDt`). Un pas exécute autant de transitions que son `dt` en demande et garde le reste pour le pas suivant : le fluide avance à la vitesse de son entraînement, quelle que soit la cadence. À cadence élevée, certains pas laissent `z` inchangé. Un `dt` valant plus de 64 transitions est refusé. Les modèles enregistrés avant la 0.2.0 ne contiennent pas ce temps et exécutent une transition par pas.

Sur GPU, un premier noyau évalue le réseau dans un seul groupe de travail ; un autre décode `x = mean + Bᵀ z` ; une interpolation trilinéaire produit la densité et les vitesses au centre des cellules de la grille de sortie.

Ce mode est une approximation peu coûteuse pour des volumes éloignés ou d’arrière-plan. Il reproduit les mouvements proches de ses scènes d’entraînement, sans résoudre les équations d’un nouvel écoulement. Il ne faut pas l’utiliser comme référence physique.
