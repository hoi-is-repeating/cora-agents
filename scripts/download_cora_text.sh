#!/bin/bash
# Download Cora abstracts aligned to the Planetoid node ordering.
# Source: https://github.com/XiaoxinHe/TAPE
#
# If the TAPE mirror changes, alternatives:
#   - https://huggingface.co/datasets/XiaoxinHe/cora
#   - manually scrape Cora raw text from https://people.cs.umass.edu/~mccallum/data.html

set -e
mkdir -p data/cora
cd data/cora

if [ -f cora_text.jsonl ]; then
  echo "cora_text.jsonl already present, skipping"
  exit 0
fi

# TAPE release format (check repo for latest structure)
wget https://raw.githubusercontent.com/XiaoxinHe/TAPE/main/dataset/cora/cora_text.jsonl \
  -O cora_text.jsonl || {
  echo "Direct download failed. Fall back to manual option:"
  echo "  1. clone https://github.com/XiaoxinHe/TAPE"
  echo "  2. find the Cora text file (title + abstract per node)"
  echo "  3. convert to JSONL with fields {node_id, title, abstract}"
  echo "  4. place at data/cora/cora_text.jsonl"
  exit 1
}

echo "saved data/cora/cora_text.jsonl"
