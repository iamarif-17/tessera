#!/usr/bin/env bash
# Downloads "Fashion Product Images (Small)" into ./data (needs the Kaggle CLI and ~/.kaggle/kaggle.json).
# Check the dataset page for its license before using it in anything commercial.
set -euo pipefail
mkdir -p data
kaggle datasets download -d paramaggarwal/fashion-product-images-small -p data --unzip
ls data | head
echo "Expected: data/styles.csv and data/images/<id>.jpg"
