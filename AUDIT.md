# Initial audit

- Main HTML combines UI, math, camera, and storage. Extract pure functions first.
- OCR loads executable third-party code at runtime. Pin and self-host dependencies before claiming offline OCR or strong privacy.
- Color detection uses nearest RGB and a single scan line; lighting, gold/silver, orientation and background can produce incorrect readings. Require confirmation.
- Camera crop is destructive; preserve original image and allow undo.
- Existing E-series decade labels and factors need regression tests; EIA aliases and shunt markings require manufacturer validation.
- Service worker network-first cache needs update and offline lifecycle tests.
- localStorage records require validation, export and migration.
- No physical iPhone validation or automated browser suite has been completed.
