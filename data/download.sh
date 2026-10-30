#!/usr/bin/env bash
# InsuranceQA V2 (Feng et al., ASRU 2015): real customer questions from insurancelibrary.com,
# answered by insurance professionals. Research use only (see the source repo's README).
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=5c380dd086067adacc2fec3bfa920a78e57bdcf6
BASE="https://raw.githubusercontent.com/shuzi/insuranceQA/$COMMIT/V2"
mkdir -p raw
for f in vocabulary InsuranceQA.label2answer.raw.encoded.gz \
         InsuranceQA.question.anslabel.raw.500.pool.solr.train.encoded.gz \
         InsuranceQA.question.anslabel.raw.500.pool.solr.valid.encoded.gz \
         InsuranceQA.question.anslabel.raw.500.pool.solr.test.encoded.gz; do
  [ -f "raw/$f" ] || curl -fsSL -o "raw/$f" "$BASE/$f"
done
# GloVe 6B 100d (Pennington et al., 2014), via the gensim-data GitHub release
[ -f raw/glove-wiki-gigaword-100.gz ] || curl -fsSL -o raw/glove-wiki-gigaword-100.gz \
  https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz
cd raw && sha256sum -c - <<'EOF'
4934d4708bf3d65f28fc984dbbfa18af9cbd2505d166a7258a1a957808559b43  glove-wiki-gigaword-100.gz
087ad8bd0254b57711082856b24d3526178b407d6f849798af1e34f599b2557d  vocabulary
25f63201c51e3e2e5c73ca30da114bf8c77c8f40194550148e469a430cceabd2  InsuranceQA.label2answer.raw.encoded.gz
818d43e0a97a850f86ab388f82ee6db19e338928c6790ccf105c110660814a17  InsuranceQA.question.anslabel.raw.500.pool.solr.train.encoded.gz
49e6fb5451fe18df85a5b0c13e44636b1d977513faa89e9534d784b40d10225a  InsuranceQA.question.anslabel.raw.500.pool.solr.valid.encoded.gz
091734d1cfdc05f954543adfda56c24d65aaf5765705f52f09c9f7dab62bac72  InsuranceQA.question.anslabel.raw.500.pool.solr.test.encoded.gz
EOF
