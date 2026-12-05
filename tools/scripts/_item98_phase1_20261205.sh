#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 98, phase 1 (this session's user approved it 2026-12-05: 「承認」; design fixed in T05
# before any number). Two modes:
#   smokes  (a) the timing smoke, 1 GPU (scripts/_item98_timing_20261205.sh);
#           (b) the sync-BN smoke of the x4 Waymo oracle config: 2 GPUs x 3, --sync_bn, --use_subset (16 frames), 7 epochs,
#               seed 666; then the gate chain on its epoch-7 checkpoint (scripts/_item98_gate_evals_20261205.sh, 1 GPU,
#               afterany) and the gate reader (CPU, afterany) into /home/koyama/data/item98/smoke: a test of the chain only,
#               its AP is never read.
#   oracle  (c) the x4 Waymo oracle: 2 GPUs x 3, --sync_bn, seed 666, the config's 7 epochs; the same gate chain into
#               /home/koyama/data/item98. Refuses unless /home/koyama/data/item98/smokes_passed exists (written by hand after
#               reading (a) and (b)), and while the queue holds 12 long GPU jobs (time limit >= 12 h) or 18 jobs.
# Records the job ids in /home/koyama/data/item98/<mode>_jobs.   bash scripts/_item98_phase1_20261205.sh smokes|oracle
# (DRY=1 prints the commands only). Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
M=${1:?usage: _item98_phase1_20261205.sh smokes|oracle}
CFG=cfgs/da-ieee-access-analysis/item98/iassd-x4-sourceonly-pb-waymo2nuscenes.yaml
OUT=/home/koyama/data/item98
mkdir -p $OUT
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
run() {  # note, sbatch args... ; prints the job id
  local n=$1; shift
  if [ "${DRY:-0}" = 1 ]; then echo "$*" >&2; echo DRY; return; fi
  WANDB_NOTES="$n" scripts/submit.sh "$@" < /dev/null | tee /dev/stderr | jid
}
chain() {  # train_job out_dir tag ; the gate evals (afterany) and the reader (CPU, afterany)
  local E R
  E=$(run "Item 98 phase 1 gate scorings (T05 §5 item 98), ANALYSIS, eval only: x4 IA-SSD Waymo oracle $1 at epoch 7 on Waymo val, twice ($3)" \
      --dependency=afterany:$1 --kill-on-invalid-dep=yes --partition=a6000_ada,a6000 --gres=gpu:1 --cpus-per-task=8 \
      --mem=96G --time=02:00:00 --job-name=i98ev$3 --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
      --wrap="bash scripts/_item98_gate_evals_20261205.sh $1")
  R=$(run "CPU only, no W&B: item 98 gate reader of eval job $E (train job $1, $3)" \
      --dependency=afterany:$E --kill-on-invalid-dep=yes --partition=a100,a6000_ada --cpus-per-task=1 --mem=4G \
      --time=00:10:00 --job-name=i98rd$3 --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
      --wrap="python3 analysis/item98_gate_read.py $E $1 $2")
  echo "$E $R"
}
singularity exec /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif python3 analysis/item98_checks.py 2>&1 \
  | tail -1 | /usr/bin/grep -q "all item-98 phase-1 config checks passed" || { echo "analysis/item98_checks.py does not pass" >&2; exit 1; }
if [ "${DRY:-0}" != 1 ]; then
  [ -e $OUT/${M}_jobs ] && { echo "already submitted: $(cat $OUT/${M}_jobs)" >&2; exit 1; }
fi
case $M in
  smokes)
    T=$(run "Item 98 phase 1 (a) (T05 §5 item 98): timing smoke of the x4 IA-SSD network on rule PB's captured frames (30386, 30421), x1 against x4 per block; no AP" \
        --partition=a6000_ada --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=02:00:00 --job-name=i98tim \
        --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt --wrap="bash scripts/_item98_timing_20261205.sh")
    S=$(run "Item 98 phase 1 (b) (T05 §5 item 98): sync-BN smoke of the x4 IA-SSD Waymo oracle config, 2 GPUs x 3, 16 frames, 7 epochs; not a result" \
        --partition=a6000_ada,a6000 --gres=gpu:2 --cpus-per-task=20 --mem=150G --time=02:00:00 --exclude=node03 \
        --job-name=i98sbn scripts/run_sourceonly_2gpu.sh $CFG 20261205_item98_smoke i98_smoke_syncbn \
        --sync_bn --use_subset --epochs 7 --seed 666)
    [ "${DRY:-0}" = 1 ] || [ -n "$T" ] && [ -n "$S" ] || { echo "smokes not both submitted (a ${T:-none}, b ${S:-none})" >&2; exit 3; }
    C=$(chain $S $OUT/smoke smoke)
    [ "${DRY:-0}" = 1 ] || echo "timing $T syncbn $S chain $C" > $OUT/smokes_jobs ;;
  oracle)
    if [ "${DRY:-0}" != 1 ]; then
      [ -e $OUT/smokes_passed ] || { echo "the smokes have not been read as passed ($OUT/smokes_passed missing)" >&2; exit 1; }
      Q=$(squeue -u koyama -h | wc -l)
      [ $((Q + 3)) -le 18 ] || { echo "only $((18 - Q)) submissions left under 18, need 3" >&2; exit 2; }
      G=$(squeue -u koyama -h -o "%b %l" | awk '$1 ~ /gpu/ { n = split($2, t, ":"); if ($2 ~ /-/ || (n == 3 && t[1] + 0 >= 12)) c++ } END { print c + 0 }')
      # LONG_CAP: 12 by the standing rule; 13 allowed by this session's user for item 93 and this phase (2026-12-05)
      [ $((G + 1)) -le ${LONG_CAP:-12} ] || { echo "$G long GPU jobs in the queue; one more exceeds ${LONG_CAP:-12}" >&2; exit 2; }
    fi
    O=$(run "Item 98 phase 1 (c) (T05 §5 item 98; this session's user approved), ANALYSIS: the x4 IA-SSD Waymo oracle (rule PB 180,224, NPOINT_LIST x4), 2 GPUs x 3 sync BN, seed 666, 7 epochs; in-run eval nuScenes val (W->N control); gate = Waymo val after training against 60.92 / 46.77" \
        --partition=a6000_ada,a6000 --gres=gpu:2 --cpus-per-task=20 --mem=150G --time=${TIME_LIMIT:-1-00:00:00} --exclude=node03 \
        --job-name=i98oW scripts/run_sourceonly_2gpu.sh $CFG 20261205_item98 i98_W_O_x4_s666 --sync_bn --seed 666)
    [ -n "$O" ] || { echo "oracle not submitted" >&2; exit 3; }
    C=$(chain $O $OUT oracle)
    [ "${DRY:-0}" = 1 ] || echo "oracle $O chain $C" > $OUT/oracle_jobs ;;
  *) echo "unknown mode $M" >&2; exit 1;;
esac
