---
id: results
title: Performances et résultats visuels
description: Comparer les temps de résolution, les résidus et les coupes de fumée.
section: Guide utilisateur
order: 7
sourceRevision: 2
parent: overview
---

## Mesures de référence {#measurements}

Ces mesures accompagnent l’implémentation initiale de CyNFS 0.1.0. Elles décrivent la machine et la scène indiquées ; reproduire le benchmark sur le matériel cible avant de choisir un solveur. Depuis, la version 0.2.0 a raccourci l’advection MacCormack d’environ 38 % sur ce GPU (0,183 → 0,115 ms en 64³, 1,43 → 0,89 ms en 128³) ; le tableau n’a pas été mesuré à nouveau.

RTX 3090, Windows, compilation Release, scène `plume-obstacle` (cylindre mobile dans une colonne ascendante, vent 0,1), 20 pas de chauffe puis 100 pas mesurés avec les horodatages GPU. Les modèles ont été entraînés à 32³ sur quatre scènes et 64 problèmes PCG, avec 1 500 étapes GPU chacun, environ 0,4 s. Les mêmes modèles sont utilisés à 64³ et 128³.

Le résidu est `‖A p + d‖ / ‖d‖` après résolution : une valeur plus petite est meilleure. La colonne « divergence RMS » est la moyenne quadratique après projection. Reproduire avec `cynfs-bench --steps 100 --warmup 20 --markdown results.md --dump-slices slices`.

| Grille | Méthode | ms / pas | Pression ms | Résidu | Divergence RMS |
| --- | --- | ---: | ---: | ---: | ---: |
| 32³ | Jacobi-60 | 0,186 | 0,125 | 0,028 | 0,0010 |
| 32³ | Jacobi-4 | 0,071 | 0,010 | 0,405 | 0,0138 |
| 32³ | CyNFS tiny + 4 | 0,133 | 0,067 | 0,125 | 0,0046 |
| 32³ | CyNFS balanced + 4 | 0,136 | 0,075 | 0,118 | 0,0043 |
| 32³ | Latent, mode 2 | 0,167 | — | — | — |
| 64³ | Jacobi-60 | 0,553 | 0,251 | 0,067 | 0,0028 |
| 64³ | Jacobi-4 | 0,325 | 0,019 | 0,532 | 0,0206 |
| 64³ | CyNFS tiny + 4 | 0,562 | 0,264 | 0,172 | 0,0069 |
| 64³ | CyNFS balanced + 4 | 0,629 | 0,328 | 0,146 | 0,0058 |
| 64³ | Latent, mode 2 | 0,264 | — | — | — |
| 128³ | Jacobi-60 | 4,829 | 2,554 | 0,234 | 0,0074 |
| 128³ | Jacobi-4 | 2,495 | 0,182 | 0,640 | 0,0285 |
| 128³ | CyNFS tiny + 4 | 4,141 | 1,850 | 0,293 | 0,0091 |
| 128³ | CyNFS balanced + 4 | 4,556 | 2,276 | 0,247 | 0,0076 |
| 128³ | Latent, mode 2 | 0,277 | — | — | — |

En `Inline`, les temps de pression tiny / balanced sont de 0,18 / 0,27 ms à 32³, 0,93 / 1,35 ms à 64³ et 7,05 / 10,31 ms à 128³, pour les mêmes résidus qu’en `Batch`.

À 128³ en tiny/batch : pyramide 0,07 ms ; caractéristiques 0,84 ms ; inférence 0,72 ms ; dispersion 0,03 ms ; quatre passes d’affinage 0,18 ms.

### Interpréter les résultats

- À budget égal de quatre passes de Jacobi, la prédiction divise le résidu par 2,2 à 3,6 et la divergence RMS par 3 à 3,7.
- À 128³, la pression neuronale coûte moins que Jacobi-60 : 1,85 contre 2,55 ms, ou 2,28 ms en balanced, avec un résidu balanced de 0,25 contre 0,23. À 32³ et 64³, Jacobi-60 est 2 à 4 fois plus précis, pour un coût similaire à 64³ ou seulement deux fois supérieur à 32³. Les petites grilles convergent bien et les coûts fixes y dominent.
- Les caractéristiques normalisées permettent de réutiliser un modèle 32³ à 64³ ou 128³. L’erreur augmente toutefois avec la résolution, comme pour les autres solveurs à coût fixe.
- Sans affinage, la prédiction seule laisse un résidu d’environ 0,68 à 64³. Le réseau représente les basses fréquences ; les deux à quatre passes de Jacobi retirent les erreurs de haute fréquence et font partie de la méthode.
- Le mode latent K = 32, grille latente 16³, coûte 0,17 à 0,28 ms par pas, sous l’objectif de 0,3 ms. Sa précision reste celle de 16³ : erreur de densité en évolution autonome d’environ 0,6 relatif sur une scène apprise. Le mouvement est plausible, sans trajectoire exacte.

Les coupes `--dump-slices` proviennent d’une grille 64³, après 150 pas, en z = 32 : `gt_smoke_60jac.ppm`, `jacobi_4_only.ppm`, `cynfs_pressure_4polish.ppm` et `divergence_heatmap.ppm`. La comparaison de divergence utilise le même `u*` et la même échelle de couleur.

| Mesure | Jacobi-4 | CyNFS + 4 | Jacobi-60 |
| --- | ---: | ---: | ---: |
| Maximum de divergence absolue | 0,356 | 0,163 | 0,045 |
| Divergence RMS | 0,0098 | 0,0059 | 0,0029 |
| Masse de fumée après 150 pas | 6482 | 6986 | 7715 |

## Coupe de fumée {#smoke}

Sortie réelle du benchmark : modèle neuronal de pression suivi de quatre passes de Jacobi, grille 64³ après 150 pas, coupe centrale selon Z. Il s’agit d’une coupe du champ de densité, pas d’un rendu volumétrique.

```image
{"id":"smoke-slice","src":"assets/neural-pressure.png","alt":"Coupe centrale de densité d’une colonne de fumée autour d’un obstacle, pression neuronale et quatre passes de Jacobi","controls":"minimal"}
```

## Comparaison de divergence {#divergence}

Même vitesse intermédiaire et même échelle de couleur. De gauche à droite : Jacobi-4, CyNFS + 4, Jacobi-60. Les régions claires indiquent une divergence absolue plus élevée.

```image
{"id":"divergence-slice","src":"assets/divergence-comparison.png","alt":"Comparaison de divergence absolue : Jacobi-4, CyNFS avec quatre passes, Jacobi-60","controls":"minimal"}
```
