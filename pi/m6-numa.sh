#!/usr/bin/env bash
# M6: why is decode with repacked (anonymous) weights slower than with the
# file-mapped weights at T=3/4?  Diagnosis note: m6-numa-diagnosis.md (side
# session notes). Read-only facts first, then the timed experiments, most
# decisive first, under a wall-time budget (default 690 s, BUDGET_S=...).
#
#   ~/pi-infer/bin/pi-lock run pi-infer "M6 numa" -- ~/pi-infer/m6/m6-numa.sh
#
# (Started without the lock, it re-executes itself through that wrapper; a
# lock held by anyone else makes it stop.) Needs ~/pi-infer/m6/pinfer-musl.
# Optional tools, each feature-tested: numactl, python3, ~/pi-infer/bin/membw,
# ~/pi-infer/bin/pinfer-measure. Uses only `sudo -n pinfer-benchmode on|off`.
# Writes only under ~/pi-infer/{tmp,logs}; the 2.2 GB model copy of E6 is
# deleted on exit.
#
# Every timed line is bracketed by temperature and throttle readings; a line
# with a peak >= 75 C or a throttle bit that changed gets valid=0 (METHOD.md).
# Grep `^RESULT` for the data. Sections (see the note's decision table):
#   F  facts            H6 (node placement), H5 (page size), H1 (balancing on?)
#   P  probes T=4       H1 (hint faults), H5 (dTLB walks), H6 (numa_maps)
#   E1 ABBA T=4         is the M5 gap real (H8)?
#   E2 numactl          H1 / H6 causal test (explicit interleave, no MOF)
#   E3 gemv sweep       H2 (partition-stride aliasing), membw ceilings
#   E4 ABBA T=1         gap only with threads (H1, H2) or at T=1 too (H3-H5)?
#   E5 code hooks       only if the flags exist (note: "Code hooks wanted")
#   E6 fresh copy       H4 (freshly allocated frames vs aged page cache)
#   E7 AB T=3, T=2      if time is left
set -uo pipefail

LOCKW=$HOME/pi-infer/bin/pi-lock
holder_pid=$(sed -n 's/^pid=//p' "$HOME/pi-lock.d/pi-infer" 2>/dev/null)
if [[ $(cut -d' ' -f1 "$HOME/pi-lock" 2>/dev/null) != pi-infer || $holder_pid != "$PPID" ]]; then
  [[ ${M6_REEXEC:-} == 1 ]] && { echo "m6-numa: lock not held by my wrapper; stop" >&2; exit 1; }
  M6_REEXEC=1 exec "$LOCKW" run pi-infer "M6 numa" -- "$0" "$@"
fi

D=$HOME/pi-infer/m6
P=$D/pinfer-musl
M=$HOME/pi-infer/models/qwen3-1.7b-q8_0.gguf
TMP=$HOME/pi-infer/tmp/m6-numa.$$
COPY=$HOME/pi-infer/tmp/m6-copy-$$.gguf
LOGDIR=$HOME/pi-infer/logs
MEMBW=$HOME/pi-infer/bin/membw
MEASURE=$HOME/pi-infer/bin/pinfer-measure
BUDGET_S=${BUDGET_S:-690}
COOL_MC=${COOL_MC:-57000}
mkdir -p "$TMP" "$LOGDIR"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
cd "$D" || exit 1
[[ -x $P && -r $M ]] || { echo "missing $P or $M" >&2; exit 1; }

cleanup() {
  rm -f "$COPY"
  rm -rf "$TMP"
  sudo -n /usr/local/sbin/pinfer-benchmode off
}
trap cleanup EXIT

temp() { cat /sys/class/thermal/thermal_zone0/temp; }
thr() { vcgencmd get_throttled | cut -d= -f2; }
state() { echo "state temp_mC=$(temp) throttled=$(thr)"; }
# Same start temperature for every timed line (DRAM refresh also depends on
# temperature), but never wait more than 45 s.
cool() {
  local i
  for i in $(seq 9); do
    (($(temp) < COOL_MC)) && return 0
    sleep 5
  done
  echo "note: still $(temp) mC after 45 s" >&2
}
have_time() { ((SECONDS + $1 < BUDGET_S)); }
skip() { echo "RESULT sec=skip what=$1 reason=${2:-budget} elapsed_s=$SECONDS"; }
jnum() { grep -o "\"$1\":[-0-9.e]*" "$2" | head -1 | cut -d: -f2; }

# The CPU sets of M5: fill from the top, CPU 0 (IRQs) last.
cpus=([1]=3 [2]=2,3 [3]=1,2,3 [4]=0-3)
NN=$(ls -d /sys/devices/system/node/node[0-9]* 2>/dev/null | wc -l)
PAGE=$(getconf PAGESIZE)
HAVE_NUMACTL=0; command -v numactl >/dev/null && HAVE_NUMACTL=1
HAVE_PY=0; command -v python3 >/dev/null && HAVE_PY=1

VMKEYS="numa_hint_faults numa_hint_faults_local numa_pte_updates numa_pages_migrated pgmigrate_success pgfault numa_interleave numa_miss numa_foreign"
vm_read() {
  awk -v keys="$VMKEYS" 'BEGIN{n=split(keys,k," "); for(i=1;i<=n;i++) w[k[i]]=1}
    ($1 in w){printf "%s=%s ", $1, $2}' /proc/vmstat
}
vm_delta() {
  awk -v a="$1" -v b="$2" 'BEGIN{n=split(a,x," "); for(i=1;i<=n;i++){split(x[i],p,"="); A[p[1]]=p[2]}
    m=split(b,y," "); for(i=1;i<=m;i++){split(y[i],q,"="); printf "d_%s=%d ", q[1], q[2]-A[q[1]]}}'
}

# numa_maps of a pid, summed per kind (anon / gguf file / other file).
numa_summary() { # pid tag
  cp "/proc/$1/numa_maps" "$LOGDIR/m6-numa_maps-$2-$STAMP.txt" 2>/dev/null || return 0
  awk -v tag="$2" -v nn="$NN" '
    { kind = "other"
      if ($0 ~ /\.gguf/) kind = "gguf"; else if ($0 ~ / anon=/) kind = "anon"; else if ($0 ~ / file=/) kind = "file"
      pol[kind "/" $2] = 1
      for (i = 3; i <= NF; i++) {
        if ($i ~ /^N[0-9]+=/) { split($i, a, "="); c[kind, substr(a[1], 2)] += a[2]; t[kind] += a[2] }
        if ($i ~ /^kernelpagesize_kB=/) { split($i, b, "="); kp[kind "/" b[2]] = 1 }
      } }
    END { for (k in t) { s = "RESULT sec=numa_maps tag=" tag " kind=" k " pages=" t[k]
            for (n = 0; n < nn; n++) s = s " N" n "=" (c[k, n] + 0); print s }
          for (p in pol) print "RESULT sec=numa_maps tag=" tag " kind_policy=" p
          for (q in kp) print "RESULT sec=numa_maps tag=" tag " kind_pagesize_kB=" q }' "$LOGDIR/m6-numa_maps-$2-$STAMP.txt"
  grep -E '^(Rss|Anonymous|AnonHugePages|FilePmdMapped|Shared_Clean|Private_Dirty):' "/proc/$1/smaps_rollup" 2>/dev/null |
    awk -v tag="$2" '{printf "RESULT sec=smaps tag=%s %s=%s\n", tag, substr($1,1,length($1)-1), $2}'
  grep -i numa "/proc/$1/sched" 2>/dev/null | tr -s ' ' | sed "s/^/sched[$2]: /"
}

# Node of every page of a file mapping or of a fresh anonymous mapping
# (move_pages with nodes=NULL, allowed for one's own pages). Read-only.
node_scan() { # tag file|anon [path]
  ((HAVE_PY)) || { echo "RESULT sec=nodes tag=$1 skipped=no_python3"; return 0; }
  python3 - "$1" "$2" "${3:-}" "$NN" "$LOGDIR/m6-nodes-$1-$STAMP.txt" <<'PY'
import collections, ctypes, os, sys
tag, kind, path, nn, dump = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
libc.syscall.restype = ctypes.c_long
PAGE = os.sysconf("SC_PAGESIZE")
NR_MOVE_PAGES = 239  # asm-generic table, arm64
if kind == "file":
    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    addr = libc.mmap(None, size, 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
else:
    size = 256 << 20
    addr = libc.mmap(None, size, 3, 0x22, -1, 0)  # RW, MAP_PRIVATE|MAP_ANONYMOUS
if addr in (None, ctypes.c_void_p(-1).value):
    sys.exit("mmap failed")
npages = (size + PAGE - 1) // PAGE
resident = -1
if kind == "file":
    vec = (ctypes.c_ubyte * npages)()
    if libc.mincore(ctypes.c_void_p(addr), size, vec) == 0:
        resident = sum(v & 1 for v in vec) / npages
    for i in range(npages):
        ctypes.string_at(addr + i * PAGE, 1)
else:
    ctypes.memset(addr, 1, size)  # one thread first-touches, as Model::repack does
nodes = []
CH = 4096
for s in range(0, npages, CH):
    n = min(CH, npages - s)
    pages = (ctypes.c_void_p * n)(*[addr + (s + i) * PAGE for i in range(n)])
    st = (ctypes.c_int * n)()
    r = libc.syscall(ctypes.c_long(NR_MOVE_PAGES), ctypes.c_long(0), ctypes.c_ulong(n), pages, None, st, ctypes.c_int(0))
    if r != 0:
        sys.exit("move_pages errno %d" % ctypes.get_errno())
    nodes.extend(st)
ok = [x for x in nodes if x >= 0]
h = collections.Counter(ok)
pairs = [(a, b) for a, b in zip(nodes, nodes[1:]) if a >= 0 and b >= 0]
plus1 = sum(b == (a + 1) % nn for a, b in pairs) / max(1, len(pairs))
same = sum(b == a for a, b in pairs) / max(1, len(pairs))
base = addr // PAGE if kind == "anon" else 0
cs = collections.Counter((x - (base + i)) % nn for i, x in enumerate(nodes) if x >= 0)
rule = cs.most_common(1)[0][1] / max(1, len(ok)) if cs else 0
with open(dump, "w") as f:  # one char per page, for offline alias analysis
    f.write("".join(str(x) if 0 <= x < 10 else "?" for x in nodes) + "\n")
print("RESULT sec=nodes tag=%s kind=%s pages=%d valid=%d resident_before=%.3f %s next_is_plus1=%.3f same_as_prev=%.3f index_rule=%.3f"
      % (tag, kind, npages, len(ok), resident, " ".join("N%d=%d" % (k, h.get(k, 0)) for k in range(nn)), plus1, same, rule))
PY
}

# One timed `pinfer bench` tg64 line. Prefix commands (numactl ...) follow.
bench_run() { # exp arm T rep [prefix...]
  local exp=$1 arm=$2 t=$3 rep=$4; shift 4
  # M5's general pass (--no-fast), so that repack vs no-repack differ only in the weights' layout and backing;
  # arms with `fast` in their name use the M6 decode path.
  local flags=() model=$M
  [[ $arm == *fast* ]] || flags+=(--no-fast)
  [[ $arm == *norepack* ]] && flags+=(--no-repack)
  [[ $arm == copy* ]] && model=$COPY
  cool
  local t0 th0 v0 v1 t1 th1 ts sd lm valid
  t0=$(temp); th0=$(thr); v0=$(vm_read)
  echo "flags: exp=$exp arm=$arm T=$t rep=$rep prefix=[$*]"
  TIMEFORMAT='%R %U %S'
  { time "$@" taskset -c "${cpus[$t]}" "$P" bench -m "$model" -p 0 -n 64 -r 2 -t "$t" -o jsonl \
      ${flags[@]+"${flags[@]}"} > "$TMP/out" 2> "$TMP/err"; } 2> "$TMP/time"
  v1=$(vm_read); t1=$(temp); th1=$(thr)
  cat "$TMP/out"; tail -2 "$TMP/err"
  ts=$(jnum avg_ts "$TMP/out"); sd=$(jnum stddev_ts "$TMP/out"); lm=$(jnum load_ms "$TMP/out")
  valid=1; { ((t1 >= 75000)) || [[ $th0 != "$th1" || $th1 != 0x0 ]]; } && valid=0
  read -r wr wu ws < <(tail -1 "$TMP/time")
  echo "RESULT exp=$exp arm=$arm T=$t rep=$rep tg_ts=${ts:-NA} sd_ts=${sd:-NA} load_ms=${lm:-NA} wall_s=$wr user_s=$wu sys_s=$ws temp0=$t0 temp1=$t1 thr0=$th0 thr1=$th1 valid=$valid $(vm_delta "$v0" "$v1")"
}

# One `pinfer gemv` line; nodeoff = fake node offset (in pages mod NN) of each
# worker's partition start in the packed quants (8192 B per 4-row group at
# cols=2048), assuming node = virtual page mod NN (checked in F by node_scan).
gemv_run() { # tag T rows [extra gemv flags] -- [prefix...]
  local tag=$1 t=$2 rows=$3; shift 3
  local extra=()
  while [[ $# -gt 0 && $1 != -- ]]; do extra+=("$1"); shift; done
  [[ ${1:-} == -- ]] && shift
  cool
  local t0 th0 t1 th1 v0 v1 g valid per off="" i
  per=$(((rows / 4 + t - 1) / t))
  for ((i = 0; i < t; i++)); do off+="$(awk -v i=$i -v p=$per -v pg=$PAGE -v nn=$NN 'BEGIN{x=i*p*8192/pg; printf "%g", x-nn*int(x/nn)}')/"; done
  t0=$(temp); th0=$(thr); v0=$(vm_read)
  "$@" taskset -c "${cpus[$t]}" "$P" gemv -t "$t" -r 3 --rows "$rows" --cols 2048 ${extra[@]+"${extra[@]}"} > "$TMP/gout" 2> "$TMP/gerr"
  v1=$(vm_read); t1=$(temp); th1=$(thr)
  cat "$TMP/gout"
  g=$(jnum avg_gb_s "$TMP/gout")
  valid=1; { ((t1 >= 75000)) || [[ $th0 != "$th1" || $th1 != 0x0 ]]; } && valid=0
  echo "RESULT exp=gemv tag=$tag T=$t rows=$rows per_groups=$per nodeoff=${off%/} extra=[${extra[*]:-}] prefix=[$*] gb_s=${g:-NA} temp0=$t0 temp1=$t1 thr0=$th0 thr1=$th1 valid=$valid $(vm_delta "$v0" "$v1")"
}

sudo -n /usr/local/sbin/pinfer-benchmode on
echo "== m6-numa $STAMP budget=${BUDGET_S}s"
state

echo "== F: facts (read-only)"
echo "RESULT sec=facts kernel=$(uname -r) pagesize=$PAGE nproc=$(nproc) nodes=$NN numactl=$HAVE_NUMACTL python3=$HAVE_PY"
echo "cmdline: $(sed -E 's/(macaddr=)[0-9A-Fa-f:]+/\1xx:xx:xx:xx:xx:xx/' /proc/cmdline)"
taskset -p $$
for f in possible online has_cpu has_normal_memory; do
  [[ -r /sys/devices/system/node/$f ]] && echo "node/$f: $(cat /sys/devices/system/node/$f)"
done
for n in /sys/devices/system/node/node[0-9]*; do
  echo "$(basename "$n"): cpus=[$(cat "$n/cpulist")] distance=[$(cat "$n/distance")] $(grep -E 'MemTotal|MemFree|FilePages|AnonPages' "$n/meminfo" | awk '{printf "%s=%s ", $3, $4}')"
done
grep -E '^(MemTotal|MemFree|MemAvailable|Cached|AnonPages|Mapped|Shmem|AnonHugePages|FileHugePages|ShmemHugePages|HugePages_Total|Hugepagesize):' /proc/meminfo
for f in /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag \
         /sys/kernel/mm/transparent_hugepage/shmem_enabled /sys/kernel/mm/ksm/run /sys/kernel/mm/lru_gen/enabled \
         /sys/kernel/mm/numa/demotion_enabled /proc/sys/kernel/numa_balancing /proc/sys/vm/zone_reclaim_mode \
         /proc/sys/vm/watermark_scale_factor /proc/sys/vm/min_free_kbytes /proc/sys/vm/numa_stat; do
  if [[ -r $f ]]; then echo "RESULT sec=facts $f=$(tr ' ' '_' < "$f")"; else echo "RESULT sec=facts $f=absent"; fi
done
ls -d /sys/kernel/mm/transparent_hugepage/hugepages-* /sys/kernel/mm/hugepages/* 2>/dev/null | tr '\n' ' '; echo
grep -E '^numa_|^thp_fault_alloc|^pgmigrate_success' /proc/vmstat | tr '\n' ' '; echo
echo "self numa_maps policies: $(awk '{print $2}' /proc/self/numa_maps | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
grep -E '^(Cpus_allowed_list|Mems_allowed_list):' /proc/self/status
cat /proc/self/cgroup
cg=$(cut -d: -f3 /proc/self/cgroup | head -1)
for f in memory.max cpuset.mems.effective memory.numa_stat; do
  [[ -r /sys/fs/cgroup$cg/$f ]] && echo "cgroup $f: $(head -c 300 "/sys/fs/cgroup$cg/$f" | tr '\n' ' ')"
done
echo "model fs: $(df -T "$M" | tail -1)"
cat /proc/buddyinfo
awk '/^Node/{z=$2" "$4} /pages free/{f=$3} /^ +min /{mn=$2} /^ +low /{lo=$2} /^ +high /{hi=$2; print "zone node " z " free=" f " min=" mn " low=" lo " high=" hi}' /proc/zoneinfo
dmesg 2>/dev/null | grep -iE 'numa|mempolicy' | head -12 || true
vcgencmd bootloader_config 2>/dev/null | grep -i sdram || echo "bootloader_config: no SDRAM_ line or not readable"
((HAVE_NUMACTL)) && numactl --hardware | head -20
node_scan anon anon
node_scan file file "$M"

echo "== P: probes T=4 (counts, numa_maps; tok/s not used)"
if [[ -x $MEASURE ]]; then
  EV=cpu_cycles=hw,inst_retired=0x08,dtlb_walk=0x34,l2d_tlb_refill=0x2d,bus_access=0x19,l2d_cache_refill=0x17,stall_backend=0x24
  for arm in repack norepack; do
    fl=(); [[ $arm == norepack ]] && fl=(--no-repack)
    cool; v0=$(vm_read)
    "$MEASURE" --cpus 0-3 --events "$EV" --out "$TMP/m-$arm.json" -- \
      "$P" bench -m "$M" -p 0 -n 32 -r 1 -t 4 -o jsonl ${fl[@]+"${fl[@]}"} > "$TMP/pout" 2>&1 &
    mpid=$!
    sleep 4
    pid=$(pgrep -n -f "pinfer-musl bench -m") && numa_summary "$pid" "probe-$arm"
    wait "$mpid"
    v1=$(vm_read)
    awk -v arm=$arm '/"[a-z0-9_]+": \{/{gsub(/[":{ ]/,""); k=$0} /"value": [0-9]+/{gsub(/[",]/,""); print "RESULT sec=pmu arm=" arm " " k "=" $2}
      /"(utime_s|stime_s|wall_s)"/{gsub(/[",]/,""); sub(/:/,"="); gsub(/ /,""); print "RESULT sec=pmu arm=" arm " " $0}' "$TMP/m-$arm.json"
    echo "RESULT sec=probe arm=$arm tokens=33 tg_ts=$(jnum avg_ts "$TMP/pout") $(vm_delta "$v0" "$v1")"
  done
else
  skip probes no_pinfer_measure
fi

echo "== E1: ABBA T=4 (replicates M5: repack 5.82 vs no-repack 6.46)"
bench_run ab4 repack 4 1; bench_run ab4 norepack 4 1; bench_run ab4 norepack 4 2; bench_run ab4 repack 4 2

echo "== E2: numactl --interleave=all (explicit policy, no MPOL_F_MOF)"
if ((HAVE_NUMACTL)) && have_time 100; then
  bench_run numactl4 repack 4 1 numactl --interleave=all
  bench_run numactl4 norepack 4 1 numactl --interleave=all
else
  skip E2 "$([[ $HAVE_NUMACTL == 1 ]] && echo budget || echo no_numactl)"
fi

echo "== E3: gemv partition-stride sweep (rows chosen for node offsets) + membw"
if have_time 150; then
  mb() { sed -E "s#^read +T=([0-9]+) +([^:]+): +([0-9.]+) GB/s median, +([0-9.]+) best#RESULT sec=membw prefix=$1 T=\1 size=\2 median_gb_s=\3 best_gb_s=\4#"; }
  [[ -x $MEMBW ]] && "$MEMBW" --kernel read --threads 1,2,3,4 --sizes 512m --reps 5 2>&1 >/dev/null | mb none
  if [[ -x $MEMBW ]] && ((HAVE_NUMACTL)); then
    numactl --interleave=all "$MEMBW" --kernel read --threads 4 --sizes 512m --reps 5 2>&1 >/dev/null | mb numactl
  fi
  gemv_run base 1 6144
  gemv_run alias 2 6144; gemv_run spread 2 6160
  gemv_run alias 3 6144; gemv_run spread 3 6168; gemv_run spread2 3 6192
  gemv_run alias 4 6144; gemv_run spread 4 6176; gemv_run spread2 4 6208; gemv_run pairs 4 6272
  ((HAVE_NUMACTL)) && gemv_run alias-numactl 4 6144 -- numactl --interleave=all
  gemv_run head 4 151936
  ((HAVE_NUMACTL)) && gemv_run head-numactl 4 151936 -- numactl --interleave=all
else
  skip E3
fi

echo "== E4: ABBA T=1 (never measured in M5)"
if have_time 120; then
  bench_run ab1 repack 1 1; bench_run ab1 norepack 1 1; bench_run ab1 norepack 1 2; bench_run ab1 repack 1 2
else
  skip E4
fi

echo "== E5: code hooks (run only if the flags exist)"
GH=$("$P" gemv --help 2>&1); BH=$("$P" bench --help 2>&1)
if grep -q -- '--layout' <<<"$GH" && have_time 40; then
  for t in 1 4; do gemv_run layout-stored $t 6176 --layout stored; gemv_run layout-packed $t 6176 --layout packed; done
else skip hook_layout absent_or_budget; fi
if grep -q -- '--mem' <<<"$GH" && have_time 40; then
  for m in anon file anon-owner; do gemv_run mem-$m 4 6176 --mem $m; done
else skip hook_mem absent_or_budget; fi
if grep -q -- '--skew-pages' <<<"$GH" && have_time 20; then
  gemv_run skew0 4 6144 --skew-pages 0; gemv_run skew1 4 6144 --skew-pages 1
else skip hook_skew_gemv absent_or_budget; fi
if grep -q -- '--repack-backing' <<<"$BH" && have_time 50; then
  # Prefix trick: bench_run passes extra args only via arm names, so call directly.
  cool; t0=$(temp); v0=$(vm_read)
  taskset -c 0-3 "$P" bench -m "$M" -p 0 -n 64 -r 2 -t 4 -o jsonl --no-fast --repack-backing file > "$TMP/out" 2>&1
  echo "RESULT exp=hook arm=repack-backing-file T=4 tg_ts=$(jnum avg_ts "$TMP/out") temp0=$t0 temp1=$(temp) thr1=$(thr) $(vm_delta "$v0" "$(vm_read)")"
else skip hook_repack_backing absent_or_budget; fi
if grep -q -- '--skew-pages' <<<"$BH" && have_time 50; then
  cool; t0=$(temp); v0=$(vm_read)
  taskset -c 0-3 "$P" bench -m "$M" -p 0 -n 64 -r 2 -t 4 -o jsonl --no-fast --skew-pages 1 > "$TMP/out" 2>&1
  echo "RESULT exp=hook arm=repack-skew1 T=4 tg_ts=$(jnum avg_ts "$TMP/out") temp0=$t0 temp1=$(temp) thr1=$(thr) $(vm_delta "$v0" "$(vm_read)")"
else skip hook_skew_bench absent_or_budget; fi
if ((HAVE_NUMACTL == 0)) && grep -q -- '--mpol' <<<"$BH" && have_time 50; then
  cool; t0=$(temp); v0=$(vm_read)
  taskset -c 0-3 "$P" bench -m "$M" -p 0 -n 64 -r 2 -t 4 -o jsonl --no-fast --mpol interleave > "$TMP/out" 2>&1
  echo "RESULT exp=hook arm=repack-mpol-interleave T=4 tg_ts=$(jnum avg_ts "$TMP/out") temp0=$t0 temp1=$(temp) thr1=$(thr) $(vm_delta "$v0" "$(vm_read)")"
else skip hook_mpol "numactl_present_or_absent_or_budget"; fi
if grep -q -- '--numa-report' <<<"$BH"; then
  "$P" bench -m "$M" -p 0 -n 1 -r 1 -t 4 --numa-report "$LOGDIR/m6-numa-report-$STAMP.tsv" > /dev/null 2>&1
  echo "RESULT exp=hook numa_report=$LOGDIR/m6-numa-report-$STAMP.tsv"
fi

echo "== E6: fresh copy of the model (page cache allocated now, in one burst)"
avail_kb=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
disk_kb=$(df -Pk "$HOME/pi-infer/tmp" | awk 'NR==2{print $4}')
if have_time 80 && ((avail_kb > 4500000 && disk_kb > 4000000)); then
  cp "$M" "$COPY" && sync -f "$COPY" && sync
  node_scan copy file "$COPY"
  bench_run copy4 copy-norepack 4 1
  bench_run copy4 norepack 4 3
  rm -f "$COPY"
else
  skip E6 "budget_or_mem${avail_kb}kB_or_disk${disk_kb}kB"
fi

echo "== E7: AB at T=3 and T=2 (if time)"
for t in 3 2; do
  if have_time 60; then bench_run ab$t repack $t 1; bench_run ab$t norepack $t 1; else skip "E7_T$t"; fi
done
echo "== E8: the M6 decode path (fusion none) against file-mapped weights, T=4"
if have_time 60; then bench_run fast4 repack-fast 4 1; bench_run fast4 norepack 4 4; else skip E8; fi
state
echo "RESULT sec=end elapsed_s=$SECONDS"
echo "== done"
