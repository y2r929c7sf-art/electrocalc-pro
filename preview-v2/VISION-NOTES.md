# ElectroScan preview 2.0-preview.12

Tap-guided component recognition. Photographs remain in the browser; a datasheet search sends only the user-confirmed text when explicitly opened.

## Models
- Whole-board detector: wangshnegqi/pcb-component-detection-dataset-yolo, commit 0d7ae7310fa607389779b6132285336ad73e96e1; original checkpoint SHA-256 ad21e33f0962e3a23119223e0f82ef7d189ef118a8d4b79d51ab62187612e93c; exported with a restricted PyTorch weights loader. The source distributes the model under Apache-2.0. See vendor licenses.
- Local axial/radial classifier: original synthetic training script in scripts/train_local.py. The classifier's scores are not calibrated accuracy estimates and its output is constrained to suitable board images and corroborating evidence.
- Independent shape/color evidence for old olive/green PCBs. OCR uses existing locally vendored Tesseract 5.
- Runtime: ONNX Runtime Web 1.22.0 (WASM, single-threaded). The browser may need to download about 55 MB initially.

## Validation and limitations
A real ECU photo used for iterative development and tuning gave 30 correct family identifications (11 resistors, 7 diode-like axial components, 4 ICs, 8 capacitors) and 2 correctly rejected empty areas. With small shifted taps on the same photo, 31/32 matched and one was rejected. These are development-set checks, not an independent accuracy estimate. User photos are not committed to the public repository.

A separate 24-label check on three public source validation photos gave 13 correct, 10 abstentions, 1 wrong family; some label centers are on lead wires rather than component bodies. Generalization is limited. Do not treat this version as a universal component detector. No unmarked electrical value, exact part number, ratings, pinout or fault state is guaranteed by appearance. The app does not claim transistor or inductor support. Band and OCR suggestions require confirmation. A short SMD marking is not a unique manufacturer part number.

Use the app on an iPhone with a well-focused photo. Tap the component body (not the lead/solder pad). Adjust the area or retake the photo if necessary.
