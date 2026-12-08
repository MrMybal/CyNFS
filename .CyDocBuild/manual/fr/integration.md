---
id: integration
title: Intégration dans un moteur
description: Partager le périphérique Vulkan, la mémoire et le système de tâches du moteur.
section: Guide utilisateur
order: 6
sourceRevision: 1
parent: overview
---

## Ressources du moteur hôte {#host}

CyNFS suit les conventions de CyNNL 0.4. Il ne crée ni périphérique Vulkan, ni fil d’exécution, ni fenêtre.

- **Vulkan** : les sessions reçoivent un `cynnl::vk::VkContext`, généralement construit avec `VkContext::create(ExternalVkContext{...})` depuis le périphérique du moteur. Les méthodes `record*` enregistrent le calcul dans les command buffers de l’hôte. Les aides synchrones `step`, `uploadModel`, `download*` et `readStats` demandent une queue et un command pool ; elles conviennent aux outils. Les descripteurs utilisent des push descriptors et des liaisons statiques, sans arène par image. `modelUploadStagingBytes()` indique le besoin de transfert ; `StagingRange` permet d’utiliser les ressources de staging de l’hôte.
- **Shaders** : les programmes SPIR-V sont embarqués par défaut. `SpirvLibrary`, qui implémente `IShaderBinarySource`, permet de charger ou remplacer les programmes avec `loadDirectory` et `add`. Les options de compilation sont `-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`. Le module `cynfs` dans `shaders/public/cynfs.slang` expose structures de grille, indexation, interpolation trilinéaire, tests d’obstacles, stencil de Poisson, caractéristiques de pyramide et `cynfsCellFeature(s)` pour étendre la simulation dans les shaders de l’hôte.
- **Tâches CPU** : les boucles de `cynfs_core` et `cynfs_train` passent par `cynnl::parallelFor` et `parallelReduce`. Installer un `cynnl::IParallelExecutor` avec `cynnl::setParallelExecutor` pour employer le système de tâches du moteur.
- **Mémoire hôte** : les réseaux d’un `NfsModel` utilisent les conteneurs CyNNL. `cynnl::setHostAllocator` route ces allocations vers l’allocateur du moteur.
- **Profilage** : `VkNfsSession::setNeuralStageProfiler(profiler, firstQuery)` écrit six horodatages autour de la pyramide, des caractéristiques, de l’inférence, de la dispersion et de l’affinage.

Conserver le modèle pendant toute la durée de la session et les ressources Vulkan jusqu’à la fin des commandes qui les utilisent. Les méthodes `record*` enregistrent des commandes ; la soumission et la synchronisation appartiennent à l’hôte. Voir l’[API publique](doc:public-api#headers).
