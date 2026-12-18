#!/bin/bash
# EC2 インスタンス上で平滑化 本実験 v1 を最後まで回す（user-data から呼ばれる）。
# 使い方: instance_run.sh <bucket> <prefix>
# 途中で止まっても、S3 の結果を戻してから続きを回す（results.jsonl の key で再開）。
set -euxo pipefail
B="$1"; P="$2"
W=/opt/gpp; mkdir -p $W; cd $W
exec > >(tee -a $W/run.log) 2>&1
dnf install -y -q gcc git tar python3 || true
export HOME=/root CARGO_HOME=/root/.cargo RUSTUP_HOME=/root/.rustup
if [ ! -x /root/.cargo/bin/cargo ]; then
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
fi
export PATH=/root/.cargo/bin:$PATH
aws s3 cp s3://$B/$P/src.tar.gz src.tar.gz
rm -rf src && mkdir src && tar xzf src.tar.gz -C src
(cd src && cargo build --release --locked --bin gpp-pilot)
BIN=$W/src/target/release/gpp-pilot
EXP=$W/src/experiments_sa_eo/smoothing_main_v1
mkdir -p out
aws s3 sync s3://$B/$P/out out || true
( while true; do sleep 300; aws s3 sync out s3://$B/$P/out --only-show-errors || true; aws s3 cp $W/run.log s3://$B/$P/run.log --only-show-errors || true; done ) &
SYNC=$!
python3 $EXP/make_specs.py stage1 out/specs
for t in out/specs/s1_*.toml; do n=$(basename $t .toml); $BIN run --spec $t --out out/$n; done
python3 $EXP/make_specs.py stage2 out/specs out/s1_*/results.jsonl
# 重い組（Swap の A〜C）から先に回す
for t in out/specs/s2_abc_*_swap.toml out/specs/s2_abc_*_flip.toml out/specs/s2_d_*.toml; do
  n=$(basename $t .toml); $BIN run --spec $t --out out/$n
done
kill $SYNC || true
date -u > out/DONE
aws s3 sync out s3://$B/$P/out
aws s3 cp $W/run.log s3://$B/$P/run.log
shutdown -h now
