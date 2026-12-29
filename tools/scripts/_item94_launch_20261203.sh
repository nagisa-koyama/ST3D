#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 94 launcher (approved by this session's user 2026-12-03, 「承認、旧行に合わせる」):
#   cuts        GPU job scripts/_item94_cuts_20261203.sh (1 GPU), then scripts/_item94_cut_checks_20261203.sh as a CPU job
#               afterok; records "<GPU job> checks <CPU job>" in /home/koyama/data/item94/cuts and refuses a second submission
#   row <seed>  the retrained L->N row: 27594's recipe with the label-free cuts (rule B measured on the teacher as trained,
#               the user's option B of 2026-12-03; rule A), init and frozen teacher ldb35c2o epoch 30,
#               2 GPUs x 3, per-GPU BN (DSNorm), seed 666 or 667, no --ddp_sampler_seed (as 28304). Refuses until
#               /home/koyama/data/item94/cuts_ok exists (written by hand after reading the checks) and the config carries no
#               CUTS PENDING; records the job in /home/koyama/data/item94/row_s<seed>
#   DRY=1 prints the commands only.
set -u
cd /home/koyama/code/ST3D/tools
OUT=/home/koyama/data/item94
CFG=cfgs/da-ieee-access/centerpoint-st3d-dsbn-adabnteacher-labelfreecuts-lyft2nuscenes.yaml
CK=/storage/wandb/run-20260924_111041-ldb35c2o/files/ckpt/checkpoint_epoch_30.pth
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
room() {
  local Q; Q=$(squeue -u koyama -h | wc -l)
  [ $((Q + $1)) -le 18 ] || { echo "only $((18 - Q)) submissions left under 18, need $1" >&2; exit 2; }
}
case ${1:-} in
  cuts)
    GCMD=(scripts/submit.sh --partition=a6000_ada,a6000 --gres=gpu:1 --cpus-per-task=8 --mem=96G --time=01:30:00
          --exclude=node03 --job-name=i94cut --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt
          --wrap="bash scripts/_item94_cuts_20261203.sh")
    GNOTE="Item 94 (T05 §5) cut passes for L->N's retrained method row: teacher ldb35c2o ep30 adapted on nuScenes train (rule A) and on Lyft val (rule B), as-trained Lyft val beside; floor 0.0001, no W&B"
    if [ "${DRY:-0}" = 1 ]; then echo "WANDB_NOTES=\"$GNOTE\" ${GCMD[*]}"; exit 0; fi
    mkdir -p $OUT
    [ -e $OUT/cuts ] && { echo "already submitted: $(cat $OUT/cuts)" >&2; exit 1; }
    room 2
    G=$(WANDB_NOTES="$GNOTE" "${GCMD[@]}" < /dev/null | tee /dev/stderr | jid)
    [ -n "$G" ] || { echo "GPU cut-pass job not submitted" >&2; exit 3; }
    echo "$G checks none" > $OUT/cuts
    K=$(WANDB_NOTES="CPU only, no W&B: item 94 (T05 §5) cut rules, application, target dump and load checks (passes of job $G)" \
      scripts/submit.sh --dependency=afterok:$G --kill-on-invalid-dep=yes --partition=a100,a6000_ada --cpus-per-task=4 \
      --mem=48G --time=01:00:00 --job-name=i94chk --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
      --wrap="bash scripts/_item94_cut_checks_20261203.sh" < /dev/null | tee /dev/stderr | jid)
    echo "$G checks ${K:-none}" | tee $OUT/cuts;;
  row)
    S=${2:?usage: _item94_launch_20261203.sh row <666|667>}
    case $S in 666) OLD=27594;; 667) OLD=28304;; *) echo "seed 666 or 667" >&2; exit 1;; esac
    C=(scripts/submit.sh --partition=a6000_ada,a6000 --gres=gpu:2 --cpus-per-task=16 --mem=150G --time=16:00:00
       --exclude=node03 --job-name=i94l2n$S scripts/run_sourceonly_2gpu.sh $CFG 20261203_item94
       st3d_dsbn_adabnteacher_labelfreecuts_lyft2nuscenes_s$S --pretrained_model $CK --pretrained_model_teacher $CK --seed $S)
    NOTE="Item 94 (T05 §5): L->N method row retrained with the paper's label-free cuts from the same full-AdaBN teacher ldb35c2o ep30: SCORE rule B on Lyft val with the teacher as trained (user 2026-12-03, option B, for one rule across the paper) 0.226 / 0.33 / 0.35 (Car raised to its NEG), NEG rule A 0.226 / 0.248 / 0.232; otherwise 27594's recipe; seed $S, read against $OLD at the same seed; no --ddp_sampler_seed, as 28304"
    if [ "${DRY:-0}" = 1 ]; then echo "WANDB_NOTES=\"$NOTE\" ${C[*]}"; exit 0; fi
    [ -e $OUT/cuts_ok ] || { echo "$OUT/cuts_ok missing: read the cut checks first" >&2; exit 1; }
    [ -e $CFG ] || { echo "$CFG missing" >&2; exit 1; }
    /usr/bin/grep -q "CUTS PENDING" $CFG && { echo "$CFG still says CUTS PENDING" >&2; exit 1; }
    [ -e $OUT/row_s$S ] && { echo "already submitted: $(cat $OUT/row_s$S)" >&2; exit 1; }
    room 1
    J=$(WANDB_NOTES="$NOTE" "${C[@]}" < /dev/null | tee /dev/stderr | jid)
    [ -n "$J" ] || { echo "row not submitted" >&2; exit 3; }
    echo "$J" | tee $OUT/row_s$S;;
  *) echo "usage: _item94_launch_20261203.sh cuts | row <666|667>" >&2; exit 1;;
esac
