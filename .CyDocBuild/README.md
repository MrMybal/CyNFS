# Build the CyNFS manual

Requires Node.js 22+. CyDoc is pinned to the official 0.2.0 package archive in `vendor/`; it is not fetched by name from the npm registry. The archive is the CyDoc package also used by CyNNL’s manual.

```sh
cd .CyDocBuild
npm ci
npm run build
npm run check
```

Both commands regenerate `../Documentation/`. Edit `manual/en` first, translate every change in `manual/fr`, and keep page IDs, explicit anchors and revisions aligned. English is the default language. Keep maintenance notes outside the content roots.

`build.mjs` verifies the installed CyDoc version, runs its CLI, then copies the application-owned `reader.html` shell. This keeps CyNFS metadata and avoids the demo favicon reference in the generic 0.2.0 HTML shell. The actual CyDoc reader, classic-script bootstrap, styles and media modules are unchanged.

The application remains version 0.1.0; CyDoc is version 0.2.0. Only the image module is enabled. Assets are real PPM benchmark outputs converted to PNG; no renderer UI is implied. Keep the full generated `Documentation/` tree together for local reading. Source authoring files and node_modules are not part of the manual distribution.
