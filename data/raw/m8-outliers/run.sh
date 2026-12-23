cd ~/pi-infer-work; O=m8-outliers; mkdir -p $O; M=gguf/qwen3-1.7b-q4_0.gguf; F=data/m8-outliers.txt
B=src/llama.cpp-b13385/build-x86/bin/llama-perplexity
for fa in on off; do $B -m $M -f $F -c 512 -b 512 --ppl-output-type 1 -fa $fa > $O/llama-$fa.log 2>&1; echo "llama $fa rc=$?"; done
grep -E "^ +[0-9]+ +[0-9.]+ +[0-9.]+" $O/llama-on.log | tail -3
rm -f $O/pinfer.tsv; time ~/pi-infer-m8/target/release/pinfer eval ppl $M --text $F --out $O/pinfer.tsv -t 8 > $O/pinfer.log 2>&1; echo "pinfer rc=$?"; tail -9 $O/pinfer.tsv
