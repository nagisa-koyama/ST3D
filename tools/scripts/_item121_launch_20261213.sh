#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 121: the Lyft-64 lattice rows. Submits, in one go and once (refuses a second run):
#   1. the CPU check job scripts/_item121_checks_20261213.sh (identity of RING_PATTERN / RING_FOV_CUT on 48 frames, the
#      pattern, the targets; P vs L point counts, MATCHED required);
#   2. P_L64 and L_L64 at seeds 666 and 667, each 1 GPU x 6 (O_L64's layout), 30 epochs, `afterok` on the check job, so on a
#      failed check no row starts;
#   3. per row its scoring successor scripts/_item121_eval_20261213.sh (`afterany`): Lyft-64 val as trained and under AdaBN.
# Records the job ids in /home/koyama/data/item121/submitted.txt.   DRY=1 prints the commands only.
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item121
D=cfgs/da-ieee-access-analysis/factorswap-lyft64
TAG=20261213_item121
H="Item 121 (T05 §5 item 121; this session's user: 「aとb」, 「どうぞ」), labelled ANALYSIS (Lyft-64 TRAIN labels train, val labels score)"
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
run() { if [ "${DRY:-0}" = 1 ]; then printf '%q ' "$@" >&2; echo >&2; echo "submitted job 0: dry"; else "$@" < /dev/null; fi; }
[ "${DRY:-0}" = 1 ] || { [ -e $OUT/submitted.txt ] && { echo "$OUT/submitted.txt exists: already submitted" >&2; exit 1; }; }
mkdir -p $OUT
C=$(WANDB_NOTES="CPU only, no W&B: item 121 checks before the Lyft-64 lattice rows (RING_PATTERN / RING_FOV_CUT identity on 48 frames, pattern, targets; P vs L point counts, MATCHED required)" \
  run scripts/submit.sh --partition=a100,a6000_ada --cpus-per-task=8 --mem=64G --time=03:00:00 --job-name=i121chk \
  --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt scripts/_item121_checks_20261213.sh | jid)
[ -n "$C" ] || { echo "check job not submitted" >&2; exit 3; }
echo "check $C" | tee -a $OUT/submitted.txt
for S in 666 667; do
  for R in p l; do
    case $R in
      p) CFG=$D/centerpoint-factorswap-lyft64-p-ringpattern.yaml
         W="P_L64: O_L64 (31976's recipe) trained on Lyft-64 TRAIN clouds thinned to nuScenes' lattice (RING_PATTERN, recovery v2 cache, HDL-32E field of view)";;
      l) CFG=$D/centerpoint-factorswap-lyft64-l-latcount.yaml
         W="L_L64: O_L64 on the same frames with HDL-32E's field of view (RING_FOV_CUT) and random per-bin thinning to P_L64's in-grid count";;
    esac
    J=$(EST_H=4 WANDB_NOTES="$H: $W; seed $S, 1 GPU x 6, 30 epochs, Lyft-64 val in-run. Lattice term = L_L64 - P_L64 paired by seed (Table S1's rule)." \
      run scripts/submit.sh --dependency=afterok:$C --kill-on-invalid-dep=yes --partition=a6000_ada,a6000 --exclude='node[01-03]' \
      --gres=gpu:1 --cpus-per-task=6 --mem=96G --time=12:00:00 --job-name=i121${R}$S \
      scripts/run_sourceonly_2gpu.sh $CFG $TAG i121_${R}_s$S --seed $S | jid)
    [ -n "$J" ] || { echo "row $R $S not submitted" >&2; exit 3; }
    E=$(WANDB_NOTES="$H: scoring successor of $J ($R, seed $S): Lyft-64 val at epoch 30, as trained and under full AdaBN (1000 TRAIN frames, no labels)" \
      run scripts/submit.sh --dependency=afterany:$J --kill-on-invalid-dep=yes --partition=a6000_ada,a6000 --exclude='node[01-03]' \
      --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:30:00 --job-name=i121e${R}$S \
      --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt --wrap="bash scripts/_item121_eval_20261213.sh $J $R $S" | jid)
    echo "$R $S row $J successor $E" | tee -a $OUT/submitted.txt
  done
done
[ "${DRY:-0}" = 1 ] && rm -f $OUT/submitted.txt
