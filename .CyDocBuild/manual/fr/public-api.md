---
id: public-api
title: API publique et gestion des erreurs
description: Retrouver les en-têtes publics, durées de vie et conventions de statut.
section: Guide utilisateur
order: 8
sourceRevision: 2
parent: integration
---

## En-têtes publics {#headers}

| Include | Principaux points d’entrée |
| --- | --- |
| `cynfs/core/types.hpp` | `GridDims`, `SimMode`, `PressureSolver`, `SimParams`, `Status`, `Result<T>`. |
| `cynfs/core/cpu_session.hpp` | `CpuSessionDesc`, `CpuNfsSession::create(desc, model)`, `step()`, étapes séparées et accès aux champs. |
| `cynfs/core/scene.hpp` | Scènes prédéfinies, sources et obstacles. |
| `cynfs/core/format.hpp` | `NfsModel`, `loadModel`, `saveModel` et sérialisation. |
| `cynfs/train/trainer.hpp` | `generatePressureDataset`, `trainPressureModel`, `trainPressureModelCpu`, `trainPressureModelGpu` si activé, `evaluatePressureModel` et entraînement latent. |
| `cynfs/vk/vk_session.hpp` | `VkNfsSessionCreateInfo`, `VkNfsSession::create(ctx, info)`, `recordStep`, `uploadModel`, tampons de sortie. |
| `cynfs/vk/shader_source.hpp` | `IShaderBinarySource`, `SpirvLibrary`. |
| `shaders/public/cynfs.slang` | Module public Slang `cynfs`. |

`CpuNfsSession::create` renvoie `Result<CpuNfsSession>` ; `step()` et `setSolver(...)` renvoient `Status`. `VkNfsSession::create` renvoie `Result<VkNfsSession>`. Vérifier le résultat avant `.value()`. Les sessions sont déplaçables et non copiables. Un modèle transmis par pointeur doit vivre plus longtemps que la session. Les méthodes de sources et d’obstacles reçoivent des spans, renvoient un `Status` et gardent la valeur précédente quand elles en refusent une : nombre NaN ou infini, plus de 8 sources ou de 8 obstacles, masque plus petit que la grille. Les en-têtes font référence pour les surcharges et les types exacts.

## Gérer les erreurs et démarrer sur CPU {#errors}

Ce programme minimal avance d’un pas un domaine vide 16³ avec PCG sur CPU, sans modèle entraîné. Le lier à `cynfs::core`.

```cpp
#include "cynfs/core/cpu_session.hpp"
#include "cynfs/core/scene.hpp"

int main() {
    cynfs::CpuSessionDesc desc{};
    desc.dims = {16, 16, 16};
    desc.solver = cynfs::PressureSolver::Pcg;
    auto result = cynfs::CpuNfsSession::create(desc);
    if (!result) return 1;
    auto& session = result.value();
    const auto status = session.step();
    if (!status) return 2;
    return session.frame() == 1 ? 0 : 3;
}
```

Pour la pression neuronale, charger un modèle contenant un réseau de pression, choisir `solver = PressureSolver::Neural` et transmettre son adresse à `create`. Pour le mode latent, choisir `mode = SimMode::NeuralLatentFluid` avec un modèle contenant les données latentes. Traiter toute erreur avant de poursuivre. Une erreur CRC indique un modèle invalide ; ne pas désactiver les vérifications.

## Détecter et récupérer un état perdu {#recovery}

Une simulation peut encore déborder avec des entrées finies. `step()` renvoie alors `OutOfRange` dans les deux sessions. Les hôtes qui appellent les étapes utilisent `checkState()`. Avec Vulkan, pour ne pas attendre le GPU, copier `statsBuffer()` avec l’image et donner le `GpuStepStats` à `cynfs::vk::checkStepStats`. Appeler `reset()` pour repartir de l’état initial : la scène, les paramètres, le solveur et le modèle sont conservés.

## Séparer les étapes {#stages}

Ordre CPU : `beginStep`, `advect`, `prepareProjection`, `solvePressure`, `project`, `endStep`. Vérifier `solvePressure` avant de projeter. Équivalents Vulkan : `recordBeginStep`, `recordAdvect`, `recordPrepareProjection`, `recordSolvePressure`, `recordProject`, puis `endStep`. Sinon, appeler `step()` sur CPU ou `recordStep(cmd)` avec Vulkan. L’hôte soumet les commandes GPU et conserve les ressources jusqu’à leur achèvement.
