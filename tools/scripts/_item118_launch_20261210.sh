#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 118 (this session's user 2026-12-10, 「B」): item 98's x4 IA-SSD P and L rows on five targets
# at --seed 667, 1 GPU x 6. Each row is the seed-666 job's command with the seed, the tags and the output directory changed:
# same config, launcher, CPUs, memory and scoring steps. Then one eval job (Waymo P / L under AdaBN, item 109's driver) and one
# CPU read. Writes <target> <row> <job> lines to /home/koyama/data/item118/jobs.tsv; a row already there is not resubmitted.
#   DRY=1 bash scripts/_item118_launch_20261210.sh      prints the sbatch arguments
#   bash scripts/_item118_launch_20261210.sh            submits (from ST3D/tools)
set -eu
cd /home/koyama/code/ST3D/tools
DRY=${DRY:-0}
D=/home/koyama/data/item118
A=cfgs/da-ieee-access-analysis/item98
L=scripts/run_sourceonly_2gpu.sh
[ "$DRY" = 1 ] || { mkdir -p $D/done; touch $D/jobs.tsv; }
COMMON=(--partition=a6000_ada,a6000 --exclude='node[01-03]' --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt)

submit() {   # submit <sbatch args...>: prints the job id
  if [ "$DRY" = 1 ]; then printf '%q ' "$@" >&2; echo >&2; echo 0; return; fi
  scripts/submit.sh "$@" | tee -a $D/submit.log | sed -n 's/^submitted job \([0-9]*\):.*/\1/p'
}

# target | row | seed-666 job | config | est h | cpus | mem | limit | scoring steps after training
K_P=$A/iassd-x4-ringpattern-pb-kitti2kitti-fovcrop-noros-zshift.yaml
K_L=$A/iassd-x4-latcount-pb-kitti2kitti-fovcrop-noros-zshift.yaml
rk() { echo "C=\$(bash analysis/ckpt_of_job.sh \$SLURM_JOB_ID 152) && bash analysis/eval_checkpoint.sh $2 \$C i98_K_$1_x4_s667_\${SLURM_JOB_ID}_r2 20261206_i98 < /dev/null"; }
ROWS=(
"P64|L|38611|$A/iassd-x4-latcount-pb-pandaset2nuscenes.yaml|21|10|150G|30:00:00|SEED=667 OUT_DIR=$D bash scripts/_item98_pandar64_scorings_20261207.sh \$SLURM_JOB_ID L"
"W|P|38482|$A/iassd-x4-ringpattern-pb-waymo2nuscenes.yaml|13|10|150G|20:00:00|SEED=667 bash scripts/_item98_waymo_scorings_20261206.sh \$SLURM_JOB_ID P"
"W|L|38486|$A/iassd-x4-latcount-pb-waymo2nuscenes.yaml|13|10|150G|20:00:00|SEED=667 bash scripts/_item98_waymo_scorings_20261206.sh \$SLURM_JOB_ID L"
"P64|P|38612|$A/iassd-x4-ringpattern-pb-pandaset2nuscenes.yaml|12|10|150G|24:00:00|SEED=667 OUT_DIR=$D bash scripts/_item98_pandar64_scorings_20261207.sh \$SLURM_JOB_ID P"
"L40|P|38545|$A/iassd-x4-ringpattern-pb-lyft40-lyft2nuscenes.yaml|8|6|96G|14:00:00|SEED=667 bash scripts/_item98_lyft40_scorings_20261207.sh \$SLURM_JOB_ID P"
"L40|L|38546|$A/iassd-x4-latcount-pb-lyft40-lyft2nuscenes.yaml|8|6|96G|14:00:00|SEED=667 bash scripts/_item98_lyft40_scorings_20261207.sh \$SLURM_JOB_ID L"
"PGT|P|38581|$A/iassd-x4-lattice-pb-pandargt.yaml|8|10|150G|24:00:00|bash analysis/pandaset_rule_a_of_jobs.sh $D/item98_PGT_P.txt PGT_P=\$SLURM_JOB_ID:115:1:true"
"PGT|L|38582|$A/iassd-x4-latcount-pb-pandargt.yaml|8|10|150G|24:00:00|bash analysis/pandaset_rule_a_of_jobs.sh $D/item98_PGT_L.txt PGT_L=\$SLURM_JOB_ID:115:1:true"
"K|P|38538|$K_P|6|8|96G|12:00:00|$(rk P $K_P)"
"K|L|38541|$K_L|6|8|96G|12:00:00|$(rk L $K_L)"
)
for spec in "${ROWS[@]}"; do
  IFS='|' read -r T R TWIN CFG EST CPU MEM LIM SCORE <<< "$spec"
  [ -f "$CFG" ] || { echo "missing $CFG" >&2; exit 2; }
  if [ "$DRY" != 1 ] && /usr/bin/grep -qE "^$T $R " $D/jobs.tsv; then echo "$T $R already submitted"; continue; fi
  export EST_H=$EST
  export WANDB_NOTES="Item 118 (T05 §5 item 118; this session's user 2026-12-10), ANALYSIS (target labels train and score): the x4 IA-SSD $T row $R of item 98 at seed 667, the command of its seed-666 twin $TWIN with only the seed changed; 1 GPU x 6; scored as the twin. Gives the IA-SSD lattice term L - P a second seed."
  J=$(submit "${COMMON[@]}" --gres=gpu:1 --cpus-per-task=$CPU --mem=$MEM --time=$LIM --job-name=i118$T$R \
    --wrap="bash $L $CFG 20261210_item118 i118_${T}_${R}_x4_s667 --seed 667; $SCORE; touch $D/done/\$SLURM_JOB_ID")
  [ -n "$J" ] || { echo "submission of $T $R failed" >&2; exit 3; }
  if [ "$DRY" != 1 ]; then echo "$T $R $J" >> $D/jobs.tsv; echo "$T $R $J"; fi
done
unset EST_H
[ "$DRY" = 1 ] && { WP=1; WL=2; ALL=1:2; } || {
  WP=$(awk '$1=="W" && $2=="P"{print $3}' $D/jobs.tsv); WL=$(awk '$1=="W" && $2=="L"{print $3}' $D/jobs.tsv)
  ALL=$(awk '{printf "%s%s", (NR>1?":":""), $3}' $D/jobs.tsv); }
export WANDB_NOTES="Item 118 (T05 §5 item 118), ANALYSIS, eval only: the seed-667 x4 IA-SSD Waymo rows P $WP and L $WL as trained and under full AdaBN, item 109's procedure; a none scoring that misses its check is drawn once more."
E=$(submit "${COMMON[@]}" --dependency=afterany:$WP:$WL --kill-on-invalid-dep=yes --gres=gpu:1 --cpus-per-task=8 --mem=64G \
  --time=06:00:00 --job-name=i118ada --wrap="bash scripts/_item118_adabn_waymo_20261210.sh $WP $WL")
echo "adabn $E"
export WANDB_NOTES="CPU only, no W&B: item 118 reader (T05 §5 item 118): IA-SSD lattice term at seeds 666 / 667 on five targets, Waymo under AdaBN."
C=$(submit --partition=a100,a6000_ada --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt --dependency=afterany:$ALL:$E \
  --kill-on-invalid-dep=yes --cpus-per-task=2 --mem=8G --time=00:30:00 --job-name=i118read --wrap="python3 analysis/item118_read.py $D")
echo "read $C"
