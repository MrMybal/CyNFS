---
id: model-format
title: Le format de modèle .cynfs
description: Enregistrer, charger et valider les fichiers de modèle versionnés.
section: Guide utilisateur
order: 5
sourceRevision: 2
parent: training
---

## Structure et sommes de contrôle {#layout}

Le format est en version 1, en petit-boutiste. Chaque CRC est contrôlé au chargement ; une corruption produit `StatusCode::ChecksumMismatch`.

```text
En-tête : 64 octets
  char magic[8]        "CYNFS\0\r\n"
  u32  formatVersion   1
  u32  flags           bit 0 : pression ; bit 1 : latent
  u32  sectionCount
  u32  headerSize      64
  u64  totalFileSize
  u32  payloadCrc32    CRC32 IEEE de [headerSize, totalFileSize)
  u32  headerCrc32     CRC32 de [0, 36)
  u8   reserved[24]

Table des sections : sectionCount × 32 octets
  char tag[4]; u32 flags; u64 offset; u64 byteSize; u32 crc32; u32 reserved
  Les positions des sections sont alignées sur 64 octets.

PINF  Paramètres de pression, 64 octets : niveaux, preset, échelle K,
      affinage, λ et dimensions d’entraînement
PNET  Réseau CyNNL au format .cynnl, poids EMA inclus
LINF  Paramètres latents, 64 octets ; f32 à l’octet 28 : temps simulé d’une transition
      (0 = inconnu, fichiers enregistrés avant la 0.2.0)
LMEA  float[S] : moyenne
LBAS  float[K·S] : base
LSTA  float[5·K] : valeurs propres, zMin, zMax, zStd, dStd
LNET  Réseau d’évolution latent au format .cynnl
```

API publique dans `cynfs/core/format.hpp` : `serializeModel`, `deserializeModel`, `saveModel`, `loadModel`. L’enregistrement et le chargement refusent un modèle dont les statistiques sont inutilisables. `saveModel` écrit un autre fichier puis le renomme : une sauvegarde qui échoue garde le fichier précédent. Vérifier le `Result` ou le `Status` avant d’utiliser un modèle ; [exemple de gestion des erreurs](doc:public-api#errors).
