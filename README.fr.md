<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel local</a><br>
      <a href="https://github.com/MrMybal/CyNFS">GitHub</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNFS</strong><br><sub>Cy Neural Fluid Simulation</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.1.0</strong></a><br><strong>Distribution des sources</strong></p>
      <sub>C++20 · CPU · Vulkan optionnel</sub>
    </td>
  </tr>
</table>

<h1 align="center">CyNFS — Cy Neural Fluid Simulation</h1>

Bibliothèque C++20 autonome pour les développeurs de moteurs qui souhaitent simuler de la fumée et des gaz en 3D sur une grille eulérienne. CyNFS associe une référence CPU complète à un moteur optionnel Slang / Vulkan 1.3/1.4, avec CyNNL ≥ 0.4.0 pour l’inférence et l’entraînement neuronal. Python, PyTorch et CUDA ne sont pas nécessaires.

> **0.1.0 · Distribution des sources**
>
> Compiler les sources avec les commandes ci-dessous. Consulter les [notes de version et limites connues](VERSION.fr.md) et le [suivi des problèmes](https://github.com/MrMybal/CyNFS/issues) avant de choisir un mode de simulation.

[![Coupe centrale de densité du benchmark CyNFS, pression neuronale et quatre passes de Jacobi](assets/screenshots/neural-pressure.png)](assets/screenshots/neural-pressure.png)

L’image provient réellement du benchmark : coupe centrale de densité d’une colonne 64³ autour d’un obstacle après 150 pas. Il ne s’agit pas d’une interface de rendu volumétrique.

## Modes de simulation

| Mode | Fonctionnement | Usage prévu |
| --- | --- | --- |
| `NeuralPressureProjection` | Grille MAC, advection MacCormack, flottabilité, vorticité et obstacles ; un MLP CyNNL prédit la pression depuis une pyramide de divergence multi-échelle, puis 2 à 4 passes de Jacobi affinent le résultat. | Un budget de pression configurable pour la fumée eulérienne. |
| `NeuralLatentFluid` | État PCA avancé par un MLP CyNNL, décodé puis interpolé vers la grille de sortie. | Volumes d’arrière-plan peu coûteux, proches des scènes apprises. |

Utiliser `CpuNfsSession` sur CPU ou `VkNfsSession` avec le périphérique et les command buffers Vulkan du moteur hôte. Celui-ci peut aussi fournir son allocateur et son système de tâches via CyNNL. L’inférence GPU par lot ou intégrée, l’entraînement CPU/GPU, la sauvegarde `.cynfs` et un outil de benchmark sont inclus.

Le [manuel bilingue](Documentation/Documentation.html#/fr/overview) couvre les algorithmes, l’entraînement, l’API publique, l’intégration, le format, les mesures de référence et le dépannage. Ouvrir `Documentation/Documentation.html` depuis une copie locale en conservant tout le dossier `Documentation/DocData/` ; GitHub affiche les fichiers HTML sous forme de source.

---

## Installation

Ce dépôt fournit le code source. La configuration CPU ne demande pas Vulkan. Le moteur Vulkan nécessite un périphérique et un pilote compatibles. Des configurations de compilation Windows et Linux sont fournies ; aucun téléchargement d’application précompilée n’est proposé ici.

## Sources, compilation et bibliothèques nécessaires

Prérequis : CMake ≥ 3.23, Ninja, un compilateur C++20 (MSVC 2022, GCC ≥ 12 ou Clang ≥ 16) et CyNNL ≥ 0.4.0. Sous Windows, utiliser une console développeur Visual Studio x64 et définir `VSLANG=1033` pour le suivi des en-têtes avec Ninja. La compilation Vulkan résout également ses en-têtes, son chargeur et `slangc` via CyNNL ; la première configuration peut demander un accès réseau.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNFS.git
cd CyNFS
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
```

Pour un autre emplacement, passer `-DCYNNL_DIR=/chemin/vers/CyNNL`. Pour un paquet installé, utiliser `-DCYNFS_USE_INSTALLED_CYNNL=ON`. Dans un projet CMake hôte, lier `cynfs::core`, `cynfs::train` ou la cible optionnelle `cynfs::vk`. Activer `CYNFS_INSTALL=ON` avec CyNNL installé pour installer le paquet.

<details>
<summary>Compilation Vulkan et entraînement d’un modèle</summary>

```sh
cmake --preset vk-release
cmake --build --preset vk-release
ctest --preset vk-release
```

`CYNNL_SLANGC_PATH` permet de choisir un compilateur Slang existant. `CYNFS_EMBED_SPIRV=ON` embarque les shaders par défaut. Pour entraîner un premier modèle de pression depuis la configuration CPU :

```sh
./build/cpu-release/cynfs-train --backend cpu --mode pressure --preset tiny --grid 16 --steps 50 --out smoke.cynfs
```

Sous Windows, utiliser `build/cpu-release/cynfs-train.exe`. La configuration Vulkan ajoute `--backend gpu` et la cible `cynfs-bench`. Le manuel donne les exemples complets d’entraînement et d’intégration.

</details>

---

## Licence

CyNFS est sous [licence MIT](LICENSE). Conserver les notices complètes des dépendances lors de la distribution des composants concernés. Le tableau est un index de leurs conditions, sans remplacer les textes de licence.

| Bibliothèque · source | Licence · conditions | Utilisation / périmètre |
| --- | --- | --- |
| [CyNNL ≥ 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Exécution C++ et entraînement neuronal. |
| [Vulkan-Headers 1.4.309](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309) | [MIT / Apache-2.0 notices](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309/LICENSES) | En-têtes de compilation Vulkan optionnelle via CyNNL. |
| [volk](https://github.com/zeux/volk/tree/vulkan-sdk-1.4.309.0) | [MIT](https://github.com/zeux/volk/blob/vulkan-sdk-1.4.309.0/LICENSE.md) | Chargeur Vulkan optionnel via CyNNL. |
| [Slang 2026.23](https://github.com/shader-slang/slang/releases/tag/v2026.23) | [MIT and component notices](https://github.com/shader-slang/slang/blob/v2026.23/LICENSE) | Compilation des shaders ; absent des configurations CPU seules. |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](https://github.com/doctest/doctest/blob/v2.4.11/LICENSE.txt) | Compilation des tests uniquement. |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Génération du manuel et lecteur distribué. |
| [marked](https://github.com/markedjs/marked), [Prism](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [MIT notices](Documentation/DocData/assets/licenses/THIRD-PARTY.txt) | Compilation du manuel, coloration du code et assemblage ; aucune dépendance du moteur C++. |

## Références et liens

- [Manuel local — Français](Documentation/Documentation.html#/fr/overview) · [English](Documentation/Documentation.html#/en/overview)
- [Notes de version et limites](VERSION.fr.md)
- [CyNNL](https://github.com/MrMybal/CyNNL)
- [Dépôt et problèmes](https://github.com/MrMybal/CyNFS)
