#!/usr/bin/env bash
# Download the Kaggle dataset into data/ (public dataset, no API key needed for this URL).
set -euo pipefail
cd "$(dirname "$0")/../data"
curl -sSL -o ds.zip https://www.kaggle.com/api/v1/datasets/download/constantinwerner/qa-intents-dataset-university-domain
unzip -o -q ds.zip && rm ds.zip
ls -l
