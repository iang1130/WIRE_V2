#!/bin/bash
# 确定性测试（命令行）：用 build/wire 对同一 PLY 连续运行 10 次，
# 每次对 out/ 全部文件做 md5，比较 10 次的校验和是否完全一致。
set -e
cd /mnt/code/WIRE_V2/build
PLY=2026_10_29_16_52_50_253_6508324b-0683-4db7-9c83-94ff2d48ddcd_down_sampled.ply
OUT=/mnt/code/WIRE_V2/determinism_test/cli_checksums
mkdir -p "$OUT"

for i in $(seq 1 10); do
  ./wire "$PLY" >/dev/null 2>&1 || { echo "run $i FAILED"; exit 1; }
  (cd out && find . -type f | sort | xargs md5sum) > "$OUT/run_$i.md5"
  echo "run $i done: $(wc -l < "$OUT/run_$i.md5") files hashed"
done

ok=1
for i in $(seq 2 10); do
  if ! diff -q "$OUT/run_1.md5" "$OUT/run_$i.md5" >/dev/null; then
    ok=0; echo "DIFF: run_1 vs run_$i"
  fi
done
if [ "$ok" -eq 1 ]; then
  echo "RESULT: CLI 10 次运行 out/ 全部文件逐字节一致（确定性通过）"
else
  echo "RESULT: CLI 10 次运行存在差异！"
fi
