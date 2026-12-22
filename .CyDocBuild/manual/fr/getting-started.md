---
id: getting-started
title: Compiler et démarrer
description: Compiler la bibliothèque, entraîner un modèle et créer une session.
section: Guide utilisateur
order: 1
sourceRevision: 2
parent: overview
---

## Compiler {#build}

Prérequis : CMake ≥ 3.23, Ninja, un compilateur C++20 (MSVC 2022, GCC ≥ 12 ou Clang ≥ 16) et les sources de CyNNL 0.4.2 (ou plus récent) à côté du dépôt, dans `../CyNNL`. Un autre emplacement se configure avec `-DCYNNL_DIR=...`. Pour un paquet installé, utiliser `-DCYNFS_USE_INSTALLED_CYNNL=ON`.

La compilation Vulkan demande aussi les en-têtes et le chargeur Vulkan. CyNNL résout `slangc` via `cynnl_resolve_slangc()` : `CYNNL_SLANGC_PATH`, outils Cyngine, `VULKAN_SDK`, `SLANG_ROOT` ou téléchargement.

```powershell
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release

cmake --preset vk-release
cmake --build --preset vk-release
ctest --preset vk-release
```

| Option | Défaut | Rôle |
| --- | --- | --- |
| `CYNFS_ENABLE_VULKAN` | `ON` | Compile `cynfs_vk`. `OFF` produit une configuration CPU sans Vulkan. |
| `CYNFS_EMBED_SPIRV` | `ON` | Embarque les programmes SPIR-V ; sinon `SpirvLibrary` charge les fichiers `.spv`. |
| `CYNFS_BUILD_TRAINER_CLI`, `CYNFS_BUILD_TESTS`, `CYNFS_BUILD_BENCHMARKS` | Projet principal | Active les cibles facultatives. |
| `CYNFS_WARNINGS_AS_ERRORS` | `OFF` | Active `/WX` ou `-Werror`. |
| `CYNFS_INSTALL` | `OFF` | Installe les bibliothèques et `CyNFSConfig.cmake` ; demande un CyNNL installé. |

Avec MSVC dans une autre langue que l’anglais et Ninja, définir `VSLANG=1033` dans l’environnement de compilation. Les messages `/showIncludes` localisés peuvent empêcher Ninja de suivre les dépendances d’en-têtes, puis laisser des objets périmés.

## Premier modèle et première session {#first-session}

Entraîner un modèle ; `auto` utilise le GPU lorsqu’il est disponible, sinon le CPU :

```powershell
.uildk-release\cynfs-train.exe --mode both --preset tiny --grid 32 --steps 1500 --out smoke.cynfs
```

Dans une application Vulkan existante :

```cpp
#include "cynfs/vk/vk_session.hpp"
#include "cynfs/core/scene.hpp"

auto model = cynfs::loadModel("smoke.cynfs");
// Vérifier model ; créer ctx depuis le périphérique du moteur.
cynfs::vk::VkNfsSessionCreateInfo ci{};
ci.dims = {128, 128, 128};
ci.mode = cynfs::SimMode::NeuralPressureProjection;
ci.solver = cynfs::PressureSolver::Neural;
ci.polishIterations = 4;
ci.model = &model.value();
auto session = cynfs::vk::VkNfsSession::create(ctx, ci);
// Vérifier session et chaque Status avant de poursuivre.
session.value().uploadModel(queue, commandPool, model.value());
session.value().setSources(sources);
session.value().setObstacles(obstacles);
session.value().recordStep(cmd);
```

Cet extrait suppose que `ctx`, `queue`, `commandPool`, `cmd`, `sources` et `obstacles` sont fournis par le moteur. Lire directement les tampons `densityBuffer()` et de vitesse pour le rendu. Le modèle doit rester vivant pendant toute la session. Le [guide API](doc:public-api#errors) donne un exemple CPU complet avec vérification des erreurs. Sur CPU, créer `CpuNfsSession` puis appeler `step()`.
