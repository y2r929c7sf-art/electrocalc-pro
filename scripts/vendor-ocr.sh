#!/usr/bin/env bash
set -euo pipefail
mkdir -p vendor/ocr
npm pack tesseract.js@5.1.1 --pack-destination vendor/ocr
npm pack tesseract.js-core@5.1.1 --pack-destination vendor/ocr
tar -xOf vendor/ocr/tesseract.js-5.1.1.tgz package/dist/tesseract.min.js > vendor/ocr/tesseract.min.js
tar -xOf vendor/ocr/tesseract.js-5.1.1.tgz package/dist/worker.min.js > vendor/ocr/worker.min.js
tar -xzf vendor/ocr/tesseract.js-core-5.1.1.tgz -C vendor/ocr --strip-components=1
curl --fail --location --retry 3 https://tessdata.projectnaptha.com/4.0.0_fast/eng.traineddata.gz -o vendor/ocr/eng.traineddata.gz
rm vendor/ocr/*.tgz
test -s vendor/ocr/eng.traineddata.gz
