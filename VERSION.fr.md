# CyNFS 0.2.0

[English](VERSION.md) · [README](README.fr.md)

Distribution des sources de la bibliothèque de fluides C++20. CyNNL ≥ 0.4.2 est une dépendance distincte ; le lecteur du manuel utilise CyDoc 0.2.0.

## Changements depuis la 0.1.0

À faire lors de la mise à jour :

- CyNNL 0.4.2 ou plus récent est nécessaire. CyNFS l’importe avec `cynnl_import()`, ce qui permet à plusieurs bibliothèques basées sur CyNNL de tenir dans une même construction. `CYNFS_DOCTEST_DIR` disparaît.
- Recompiler les shaders si vous livrez vos propres fichiers `.spv` : les liaisons de `nfs_advect` (12 tampons, 20 octets de push constants) et de `nfs_divergence` (9 tampons) ont changé.
- Les fichiers `.cynfs` restent en version 1 et se chargent toujours. Les modèles latents enregistrés avant la 0.2.0 ne contiennent pas la durée d’une transition : ils en exécutent une par pas, comme avant. Les réentraîner pour qu’ils suivent `dt`.

API :

- Les méthodes de réglage des deux sessions renvoient un `Status`. Elles refusent, en gardant la valeur précédente, un nombre NaN ou infini, plus de 8 sources ou de 8 obstacles, un masque d’obstacles plus petit que la grille, un obstacle de forme inconnue et un code latent trop court.
- Nouveautés : `reset()`, `checkState()`, `VkNfsSession::statsBuffer()`, `checkStepStats()`, `validateModel()`, `validateLatent()`, `latentTransitions()`, `LatentModelInfo::transitionDt`, `PressureSolveResult::diverged`.
- `step()` renvoie `OutOfRange` quand l’état n’est plus fini ou quand PCG a divergé.
- `time()` et le temps donné à `evaluateScene()` sont en `double`.
- `buildObstacleField()` et `applySourcesAndForces()` renvoient un `Status`, `makeGpuScene()` un `Result<GpuScene>`.

Résultats :

- PCG résout les scènes contenant des poches d’air fermées, où il explosait. Son résultat ne dépend plus du nombre de fils d’exécution ; ses derniers bits peuvent différer de la 0.1.0.
- Le mode latent avance à la vitesse de son entraînement, quel que soit `dt`. Le chargement refuse un modèle dont les statistiques sont inutilisables.
- L’advection MacCormack calcule chaque trajet une seule fois : mêmes bits sur CPU, derniers bits différents sur GPU. En 64³ sur la machine de référence, environ 56 → 28 ms sur CPU et 0,18 → 0,12 ms sur RTX 3090.
- Le premier pas GPU d’une scène avec une entrée de fluide ne dépend plus de la chronologie du périphérique.
- `saveModel()` et `savePpm()` remplacent le fichier d’un seul coup : une sauvegarde qui échoue garde le précédent.

## Contenu

- Simulation eulérienne CPU, solveurs PCG/Jacobi/Gauss-Seidel rouge-noir et projection de pression neuronale.
- Sessions Vulkan optionnelles, noyaux Slang, inférence par lot ou intégrée.
- Entraînement de pression et latent, dynamique latente PCA et fichiers `.cynfs` versionnés avec CRC32.
- Intégration de l’allocateur et des tâches de l’hôte, outils de benchmark et manuel local anglais/français.

## Limites connues

- La pression neuronale demande 2 à 4 passes de Jacobi et ne remplace pas un solveur de référence convergé. Jacobi-60 est souvent préférable sur les petites grilles.
- L’advection ne conserve pas exactement la masse ; une colonne sous un plafond fermé peut perdre de la densité.
- PCG fonctionne uniquement sur CPU. L’inférence par lot nécessite une mémoire temporaire proportionnelle au nombre de cellules ; l’inférence intégrée peut être sensiblement plus lente.
- Les données d’entraînement doivent représenter les scènes visées. La dynamique latente est approximative et limitée par son apprentissage et la résolution de sa grille.
- Cellules cubiques uniformes, fumée/gaz uniquement, sans surface libre ; un seul GPU.

Consulter le [manuel](Documentation/Documentation.html#/fr/overview/limitations) et le [suivi des problèmes](https://github.com/MrMybal/CyNFS/issues).
