#!/bin/sh
# usage: build.sh <c++ compiler command> <output exe>
cd "$(dirname "$0")"
sed -e 's/#include <metal_stdlib>//' -e 's/\[\[[a-z_]*\(([0-9]*)\)\{0,1\}\]\]//g' -e 's#"../Core/#"../ACamera/Core/#' ../ACamera/Shaders/Pipeline.metal > generated.new
cmp -s generated.new generated.metal && rm generated.new || mv generated.new generated.metal
for f in kernels.cpp harness.cpp ../ACamera/Core/BurstCore.cpp ../ACamera/Core/DNGInfo.cpp; do
  o="$2.$(basename $f).o"
  [ -z "$(find $f generated.metal metal_shim.h ../ACamera/Core/*.h -newer "$o" 2>&1)" ] && continue
  $1 -std=c++20 -O2 -mf16c -mavx2 -Wall -Wno-unused-function -Wno-unused-value -c "$f" -o "$2.$(basename $f).o" & pids="$pids $!"
done
for p in $pids; do wait $p || exit 1; done
$1 -o "$2" "$2".*.o
