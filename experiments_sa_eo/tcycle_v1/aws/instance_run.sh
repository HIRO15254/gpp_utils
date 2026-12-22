#!/bin/bash
# EC2 上で tcycle_v1 の本計算と追加実験を最後まで回す（user-data から呼ばれる）。instance_run.sh <bucket> <prefix>
# 成功・失敗・時間切れのどれでも、結果を S3 に上げてから終了（terminate）する。
set -uxo pipefail
B="$1"; P="$2"
W=/opt/gpp; mkdir -p $W; cd $W
exec > >(tee -a $W/run.log) 2>&1
shutdown -h +300   # 保険: 起動から5時間で必ず止める
push() { aws s3 sync out s3://$B/$P/out --exclude "bin/*" --only-show-errors || true; aws s3 cp $W/run.log s3://$B/$P/run.log --only-show-errors || true; }
finish() { push; shutdown -h now; }
trap finish EXIT
export HOME=/root CARGO_HOME=/root/.cargo RUSTUP_HOME=/root/.rustup
mkdir -p out
aws s3 sync s3://$B/$P/out out --only-show-errors || exit 1
rm -f out/FAILED
fail() { echo "$1" > out/FAILED; exit 1; }
dnf install -y -q gcc git tar python3 || true
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable || fail rustup
export PATH=/root/.cargo/bin:$PATH
aws s3 cp s3://$B/$P/src.tar.gz src.tar.gz || fail src
rm -rf src && mkdir src && tar xzf src.tar.gz -C src
(cd src && cargo build --release --locked --bin gpp-pilot) || fail build
mkdir -p out/bin out/specs && install -m 755 src/target/release/gpp-pilot out/bin/gpp-pilot
( while true; do sleep 300; push; done ) &
T=src/experiments_sa_eo/tcycle_v1
TH=$(nproc)
python3 $T/make_main.py out/specs || fail make_main
python3 -u $T/run_specs.py out $TH $(python3 -c "
c=['n2000_d10','n2000_d20','n2000_d40','n1000_d40','n4000_d40','n4000_d80']
print(' '.join(f'main_{m}_{k}_g{g}' for k in c for g in range(8) for m in ('cool','tcycle')))") || fail main
python3 -u $T/run_specs.py out $TH $(python3 $T/make_extra.py out long) || fail long
python3 -u $T/run_specs.py out $TH $(python3 $T/make_extra.py out scan5) || fail scan5
python3 -u $T/run_specs.py out $TH $(python3 $T/make_extra.py out sparse) || fail sparse
cp $T/sparse_meta.json out/ || true
date -u > out/DONE
