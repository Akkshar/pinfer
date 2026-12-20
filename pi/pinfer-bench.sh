#!/bin/sh
# A campaign engine for pinfer: pinfer-lab calls it like llama-bench
# (`<bin> -m FILE -t N -p 512 -n 128 -o jsonl ...`). Install it next to the
# binary as `<binary>-bench`; it runs `<binary> bench` with the same arguments.
exec "${0%-bench}" bench "$@"
