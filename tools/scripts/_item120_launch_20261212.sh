#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 120 (this session's user 2026-12-12): item 98's x4 IA-SSD oracle O and density row C1 on
# six targets at --seed 667. Each row is the seed-666 job's command with the seed, the tags and the output directory changed:
# same config, launcher, GPUs, CPUs, memory and scoring steps. Waymo O is trained on 2 GPUs x 3 with --sync_bn as its twin
# 38380, adds --ddp_sampler_seed (the 2-GPU second-seed rule), and is scored on Waymo val in a 1-GPU job of its own, as 38381
# scored the twin. The other eleven rows train on 1 GPU x 6 and are scored inside their job. Then one CPU read.
# Writes "<target> <row> <job> [<scoring job>]" lines to /home/koyama/data/item120/jobs.tsv; a row already there is not
# resubmitted. The read is submitted once all twelve rows are in jobs.tsv (ONLY="<T> <R>,..." submits a subset).
#   DRY=1 bash scripts/_item120_launch_20261212.sh      prints the sbatch arguments
#   bash scripts/_item120_launch_20261212.sh            submits (from ST3D/tools)
set -eu
cd /home/koyama/code/ST3D/tools
DRY=${DRY:-0}
ONLY=${ONLY:-}
D=/home/koyama/data/item120
A=cfgs/da-ieee-access-analysis/item98
L=scripts/run_sourceonly_2gpu.sh
TAG=20261212_item120
[ "$DRY" = 1 ] || { mkdir -p $D/done; touch $D/jobs.tsv; }
COMMON=(--partition=a6000_ada,a6000 --exclude='node[01-03]' --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt)
NOTE="ANALYSIS (target labels train and score): the x4 IA-SSD %s row %s of item 98 at seed 667, the command of its seed-666 twin %s with only the seed changed%s; scored as the twin. Gives the IA-SSD density term O - C1 a second seed."

submit() {   # submit <sbatch args...>: prints the job id
  if [ "$DRY" = 1 ]; then printf '%q ' "$@" >&2; echo >&2; echo 0; return; fi
  scripts/submit.sh "$@" | tee -a $D/submit.log | sed -n 's/^submitted job \([0-9]*\):.*/\1/p'
}
wanted() { [ -z "$ONLY" ] || [[ ",$ONLY," == *",$1 $2,"* ]]; }
have() { [ "$DRY" != 1 ] && /usr/bin/grep -qE "^$1 $2 " $D/jobs.tsv; }

# re-scoring at the last epoch with the row's own config, inside the job (KITTI 152, Lyft 30)
r2() { echo "C=\$(bash analysis/ckpt_of_job.sh \$SLURM_JOB_ID $3) && bash analysis/eval_checkpoint.sh $2 \$C i98_$1_x4_s667_\${SLURM_JOB_ID}_r2 20261206_i98 < /dev/null"; }
K_O=$A/iassd-x4-sourceonly-recount-pb-kitti2kitti-fovcrop-noros-zshift.yaml
K_C1=$A/iassd-x4-density-pb-kitti2kitti-fovcrop-noros-zshift.yaml
L40_O=$A/iassd-x4-oracle-pb-lyft40.yaml
L64_O=$A/iassd-x4-oracle-pb-lyft64.yaml
L64_C1=$A/iassd-x4-global-recount-pb-lyft64.yaml
# target | row | seed-666 job | config | est h | cpus | mem | limit | scoring steps after training
ROWS=(
"P64|O|38487|$A/iassd-x4-oracle-pb-pandar64.yaml|27|10|150G|36:00:00|bash analysis/pandaset_rule_a_of_jobs.sh $D/item98_P64_O.txt P64_O=\$SLURM_JOB_ID:115:0:false"
"PGT|O|38488|$A/iassd-x4-oracle-pb-pandargt.yaml|21|10|150G|30:00:00|bash analysis/pandaset_rule_a_of_jobs.sh $D/item98_PGT_O.txt PGT_O=\$SLURM_JOB_ID:115:1:true"
"W|C1|38483|$A/iassd-x4-global-toponly-recount-pb-waymo2nuscenes.yaml|19|10|150G|26:00:00|SEED=667 bash scripts/_item98_waymo_scorings_20261206.sh \$SLURM_JOB_ID C1"
"P64|C1|38610|$A/iassd-x4-global-fovcut-recount-pb-pandaset2nuscenes.yaml|17|10|150G|30:00:00|SEED=667 OUT_DIR=$D bash scripts/_item98_pandar64_scorings_20261207.sh \$SLURM_JOB_ID C1"
"L40|O|38489|$L40_O|10|6|96G|16:00:00|$(r2 L40_O $L40_O 30)"
"K|O|38484|$K_O|10|8|96G|20:00:00|$(r2 K_O $K_O 152)"
"L40|C1|38547|$A/iassd-x4-global-recount-pb-lyft40-lyft2nuscenes.yaml|9|6|96G|16:00:00|SEED=667 bash scripts/_item98_lyft40_scorings_20261207.sh \$SLURM_JOB_ID C1"
"PGT|C1|38585|$A/iassd-x4-density-pb-pandargt.yaml|9|10|150G|24:00:00|bash analysis/pandaset_rule_a_of_jobs.sh $D/item98_PGT_C1.txt PGT_C1=\$SLURM_JOB_ID:115:1:true"
"K|C1|38544|$K_C1|6|8|96G|12:00:00|$(r2 K_C1 $K_C1 152)"
"L64|O|38490|$L64_O|3|6|96G|08:00:00|$(r2 L64_O $L64_O 30)"
"L64|C1|38522|$L64_C1|2|6|96G|06:00:00|$(r2 L64_C1 $L64_C1 30)"
)
n=0
if wanted W O && ! have W O; then
  [ -f $A/iassd-x4-sourceonly-pb-waymo2nuscenes.yaml ] || { echo "missing Waymo O config" >&2; exit 2; }
  export EST_H=42
  export WANDB_NOTES="Item 120 (T05 §5 item 120; this session's user 2026-12-12), $(printf "$NOTE" W O 38380 ' and --ddp_sampler_seed added; 2 GPUs x 3 with sync BN as the twin')"
  J=$(submit --partition=a6000_ada,a6000 --exclude='node[01-03]' --gres=gpu:2 --cpus-per-task=20 --mem=150G --time=30:00:00 \
    --job-name=i120WO $L $A/iassd-x4-sourceonly-pb-waymo2nuscenes.yaml $TAG i120_W_O_x4_s667 --sync_bn --seed 667 --ddp_sampler_seed)
  [ -n "$J" ] || { echo "submission of W O failed" >&2; exit 3; }
  unset EST_H
  export WANDB_NOTES="Item 120 (T05 §5 item 120), ANALYSIS, eval only: the seed-667 x4 IA-SSD Waymo oracle $J scored on Waymo val twice at epoch 7, as 38381 scored its twin 38380."
  S=$(submit "${COMMON[@]}" --dependency=afterany:$J --kill-on-invalid-dep=yes --gres=gpu:1 --cpus-per-task=8 --mem=64G \
    --time=03:00:00 --job-name=i120WOsc --wrap="SEED=667 bash scripts/_item98_gate_evals_20261205.sh $J; touch $D/done/$J")
  [ -n "$S" ] || { echo "submission of the W O scoring failed" >&2; exit 3; }
  if [ "$DRY" != 1 ]; then echo "W O $J $S" >> $D/jobs.tsv; echo "W O $J $S"; fi
  n=$((n+1))
fi
for spec in "${ROWS[@]}"; do
  IFS='|' read -r T R TWIN CFG EST CPU MEM LIM SCORE <<< "$spec"
  [ -f "$CFG" ] || { echo "missing $CFG" >&2; exit 2; }
  wanted $T $R || continue
  if have $T $R; then echo "$T $R already submitted"; continue; fi
  export EST_H=$EST
  export WANDB_NOTES="Item 120 (T05 §5 item 120; this session's user 2026-12-12), $(printf "$NOTE" $T $R $TWIN '; 1 GPU x 6')"
  J=$(submit "${COMMON[@]}" --gres=gpu:1 --cpus-per-task=$CPU --mem=$MEM --time=$LIM --job-name=i120$T$R \
    --wrap="bash $L $CFG $TAG i120_${T}_${R}_x4_s667 --seed 667; $SCORE; touch $D/done/\$SLURM_JOB_ID")
  [ -n "$J" ] || { echo "submission of $T $R failed" >&2; exit 3; }
  if [ "$DRY" != 1 ]; then echo "$T $R $J" >> $D/jobs.tsv; echo "$T $R $J"; fi
  n=$((n+1))
done
unset EST_H
echo "$n rows submitted"
if [ "$DRY" = 1 ]; then ALL=1:2; else
  [ "$(awk 'NF>=3' $D/jobs.tsv | wc -l)" = 12 ] || { echo "read not submitted: jobs.tsv holds fewer than 12 rows"; exit 0; }
  [ ! -s $D/read_job ] || { echo "read already submitted: $(cat $D/read_job)"; exit 0; }
  ALL=$(awk '{for (i=3; i<=NF; i++) printf "%s%s", (n++ ? ":" : ""), $i}' $D/jobs.tsv)
fi
export WANDB_NOTES="CPU only, no W&B: item 120 reader (T05 §5 item 120): IA-SSD density term O - C1 at seeds 666 / 667 on six targets."
C=$(submit --partition=a100,a6000_ada --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt --dependency=afterany:$ALL \
  --kill-on-invalid-dep=yes --cpus-per-task=2 --mem=8G --time=00:30:00 --job-name=i120read --wrap="python3 analysis/item120_read.py $D")
[ "$DRY" = 1 ] || echo "$C" > $D/read_job
echo "read $C"
