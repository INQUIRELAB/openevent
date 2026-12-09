#!/bin/bash
# EVT2/EVT3 (and EVT2.1) RAW conformance: event-vision-sdk dump-evcd vs the OpenEB reference harness .evcd, sha256 per sample.
set -u
R=${OPENEB_REF:?set OPENEB_REF to the OpenEB reference folder}
U=${OPENEVENT_CLI:-$(dirname "$0")/../target/release/event-vision-sdk}
T=$(mktemp -d)
ok=0; bad=0
for f in $R/data/*.raw; do
  b=$(basename $f .raw)
  nice -n 10 $U dump-evcd $f $T/$b.evcd >/dev/null || { echo "FAIL $b (dump error)"; bad=$((bad+1)); continue; }
  a=$(sha256sum < $T/$b.evcd | cut -d' ' -f1); o=$(sha256sum < $R/out/$b.evcd | cut -d' ' -f1)
  if [ "$a" = "$o" ]; then echo "MATCH $b $a"; ok=$((ok+1)); else echo "DIFF  $b event-vision-sdk=$a openeb=$o"; bad=$((bad+1)); fi
  rm -f $T/$b.evcd
done
rmdir $T; echo "matched=$ok differ=$bad"; [ $bad -eq 0 ]
