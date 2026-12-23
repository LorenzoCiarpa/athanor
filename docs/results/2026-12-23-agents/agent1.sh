# usage: agent1.sh <model_dir> <parallel> <ctx> <tasks> <harnesses...>   (extra serve args in SERVE_ARGS)
cd ~/Desktop/github/projects/athanor
export PATH=$HOME/.local/bin:$HOME/.nvm/versions/node/v24.21.0/bin:$PATH
M=$1 P=$2 C=$3 T=$4; shift 4
OUT=/tmp/agent_out/$(basename $M)-p$P-$(date +%H%M); mkdir -p $OUT
build/cuda/athanor serve $M --weights q8_0 --ctx $C --parallel $P --port 8093 $SERVE_ARGS > $OUT/serve.log 2>&1 &
SP=$!
until curl -s http://127.0.0.1:8093/health > /dev/null 2>&1; do sleep 3; if ! kill -0 $SP 2>/dev/null; then echo "server died"; tail -5 $OUT/serve.log; echo ALLDONE; exit 1; fi; done
for h in "$@"; do
  ATHANOR_URL=http://127.0.0.1:8093 ATHANOR_MODEL=athanor-local ATHANOR_CTX=$C TMPDIR=/tmp sh tests/conformance/run.sh $h "$T" $OUT
done
kill -INT $SP; wait $SP 2>/dev/null
echo "OUT=$OUT"
echo ALLDONE
