#!/bin/bash
# Downloads the free public series used as features: VIX / 3-month VIX (FRED), 3-month T-bill (FRED). Run from the repository root.
mkdir -p build/vol/ext && cd build/vol/ext || exit 1
for s in VIXCLS VXVCLS DTB3; do curl -sS -o $s.csv "https://fred.stlouisfed.org/graph/fredgraph.csv?id=$s"; done
echo "done: $(ls)"
