# CyNFS 0.1.0

[English](VERSION.md) · [README](README.fr.md)

Distribution des sources de la bibliothèque de fluides C++20. CyNNL ≥ 0.4.0 est une dépendance distincte ; le lecteur du manuel utilise CyDoc 0.2.0.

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
