#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="data/raw"
mkdir -p "$DATA_DIR"

echo "=== Downloading IGC2024 Filtered corpora ==="

# IGC2024 Filtered-1 (CC-BY, 794M words)
if [ ! -f "$DATA_DIR/igc2024-1-filtered-train.jsonl" ]; then
    echo "Downloading IGC2024 Filtered-1..."
    wget -c -O "$DATA_DIR/igc2024-filtered-1.zip" \
        "http://hdl.handle.net/20.500.12537/381"
    unzip -o "$DATA_DIR/igc2024-filtered-1.zip" -d "$DATA_DIR/"
    rm -f "$DATA_DIR/igc2024-filtered-1.zip"
else
    echo "IGC2024 Filtered-1 already downloaded, skipping."
fi

# IGC2024 Filtered-2 (895M words)
if [ ! -f "$DATA_DIR/igc2024-2-filtered-train.jsonl" ]; then
    echo "Downloading IGC2024 Filtered-2..."
    wget -c -O "$DATA_DIR/igc2024-filtered-2.zip" \
        "http://hdl.handle.net/20.500.12537/382"
    unzip -o "$DATA_DIR/igc2024-filtered-2.zip" -d "$DATA_DIR/"
    rm -f "$DATA_DIR/igc2024-filtered-2.zip"
else
    echo "IGC2024 Filtered-2 already downloaded, skipping."
fi

echo "=== Downloading informal corpora for Stage 4 ==="

# IGC-Social 22.10 (unannotated, ~724M words, TEI P5 XML)
if [ ! -d "$DATA_DIR/igc-social" ]; then
    echo "Downloading IGC-Social 22.10 (unannotated)..."
    mkdir -p "$DATA_DIR/igc-social"
    wget -c -O "$DATA_DIR/igc-social.zip" \
        "http://hdl.handle.net/20.500.12537/242"
    unzip -o "$DATA_DIR/igc-social.zip" -d "$DATA_DIR/igc-social/"
    rm -f "$DATA_DIR/igc-social.zip"
else
    echo "IGC-Social already downloaded, skipping."
fi

# ISLC (Icelandic Spoken Language Corpus, ~504K tokens, TEI P5 XML)
if [ ! -d "$DATA_DIR/islc" ]; then
    echo "Downloading ISLC..."
    mkdir -p "$DATA_DIR/islc"
    # The ISLC is available via CLARIN-IS; the exact download URL may need
    # to be obtained manually from repository.clarin.is after accepting
    # the user license. Place the downloaded archive here and unzip.
    echo "NOTE: ISLC may require manual download from repository.clarin.is"
    echo "      Place the archive in $DATA_DIR/ and run:"
    echo "      unzip \$DATA_DIR/islc.zip -d \$DATA_DIR/islc/"
fi

# Samrómur 21.05 — text prompts only (100K utterances, CC-BY-4.0)
if [ ! -f "$DATA_DIR/samromur_prompts.tsv" ]; then
    echo "Downloading Samrómur 21.05 metadata (text prompts)..."
    # The full dataset is ~7GB (mostly audio). We only need the metadata TSV
    # with normalized_text. Download from OpenSLR.
    wget -c -O "$DATA_DIR/samromur_metadata.zip" \
        "http://www.openslr.org/resources/112/metadata.zip" || {
        echo "NOTE: Samrómur metadata may need manual download from"
        echo "      http://www.openslr.org/112/"
        echo "      Download metadata.zip and place in $DATA_DIR/"
    }
    if [ -f "$DATA_DIR/samromur_metadata.zip" ]; then
        unzip -o "$DATA_DIR/samromur_metadata.zip" -d "$DATA_DIR/"
    fi
else
    echo "Samrómur prompts already downloaded, skipping."
fi

echo "=== Download complete ==="
echo "Files in $DATA_DIR:"
ls -lh "$DATA_DIR/"
