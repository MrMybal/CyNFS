---
id: model-format
title: The .cynfs model format
description: Save, load and validate versioned model files.
section: User guide
order: 5
revision: 2
parent: training
---

## Layout and checksums {#layout}

Version 1, little-endian, every CRC checked on load (`StatusCode::ChecksumMismatch`):

```
Header (64 bytes)
  char  magic[8]        "CYNFS\0\r\n"
  u32   formatVersion   1
  u32   flags           bit 0: pressure model, bit 1: latent model
  u32   sectionCount
  u32   headerSize      64
  u64   totalFileSize
  u32   payloadCrc32    CRC32 (IEEE) of bytes [headerSize, totalFileSize)
  u32   headerCrc32     CRC32 of bytes [0, 36)
  u8    reserved[24]
Section table (sectionCount × 32 bytes)
  char tag[4]; u32 flags; u64 offset (64-byte aligned); u64 byteSize; u32 crc32; u32 reserved
Sections
  PINF  pressure model info (64 bytes: levels, preset, output scale K, polish, λ, trained dims)
  PNET  CyNNL .cynnl network bytes (EMA weights included)
  LINF  latent model info (64 bytes; f32 at offset 28: simulated time of one transition, 0 = unknown,
        in files saved before 0.2.0)
  LMEA  float[S] mean      LBAS float[K·S] basis      LSTA float[5·K] eigenvalues, zMin, zMax, zStd, dStd
  LNET  CyNNL .cynnl bytes of the latent stepper
```

API: `serializeModel`, `deserializeModel`, `saveModel`, `loadModel` (`cynfs/core/format.hpp`). Saving and loading both refuse a model with unusable statistics. `saveModel` writes another file, then renames it: a failed save keeps the previous file.
