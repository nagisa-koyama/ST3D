#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 93, P_s->N SEED 667 (this session's user approved 2026-12-07 ~01:17 JST: "a second seed
# (667, every stage of P_s->N, the teacher included)", about 75 GPU-h). ANALYSIS. Each row is its seed-666 job's twin, the
# seed (and --ddp_sampler_seed on the 2-GPU students) and bookkeeping aside:
#   T667   twin of 38201: centerpoint-item93-t-ringpattern-pandaset2nuscenes.yaml, 1 GPU x 6, 115 ep, --seed 667
#   cuts   twin of 38288: scripts/_item93_p2n_s667_cuts_20261207.sh (rule B on PandaSet val through the scan pattern, rule A on
#          nuScenes train; outputs item93_s667_p2n_*), afterany on T667, which resolves the epoch-115 checkpoint itself
#   checks twin of 38289: scripts/_item93_p2n_s667_cut_checks_20261207.sh (CPU), afterok on the cut job
#   3b667 / 3a667  twins of 38403 / 38404: 2 GPUs x 3, 115 ep, init = teacher = T667 epoch 115, --seed 667 --ddp_sampler_seed,
#          on centerpoint-item93-s-ringpattern-st3d-pandaset2nuscenes-s667.yaml (written from the seed-667 cuts by
#          analysis/item93_p2n_s667_student_cfg.py); 3a = 3b + --set SELF_TRAIN.TAR.LOSS_WEIGHT 0.0
# Modes (DRY=1 prints the commands and submits nothing):
#   bash scripts/_item93_p2n_s667_20261207.sh chain      T667 + cut job (afterany) + CPU checks (afterok), all with
#                                                        --kill-on-invalid-dep=yes; records /home/koyama/data/item93/t_p2n_s667
#   bash scripts/_item93_p2n_s667_20261207.sh config     after the CPU checks: write the seed-667 student config and check it
#                                                        against 38403's / 38404's logged configs (the helper, in the container)
#   bash scripts/_item93_p2n_s667_20261207.sh students   3b667 and 3a667; refuses unless the T667 epoch-115 checkpoint exists, the
#                                                        seed-667 config exists and passes the helper's check, and the caps allow
#                                                        two more long GPU jobs; records /home/koyama/data/item93/s_p2n_s667
# Sizes from the seed-666 jobs' sacct Elapsed: 38201 13:24 (1 GPU, node06; 74d's LN row 37983 18:46 on node04), 38288 0:12,
# 38289 0:01, 38403 15:04 / 38404 14:34 (2 GPUs, both on node13). Limits: T 36 h (38201's own; the chain breaks on a
# TIMEOUT), cut job 2 h, CPU job 1 h, students 30 h (38403's own; rule elapsed x 1.5 + 1 h = 23.6 h).
# node[01-03] excluded (800 MHz CPUs, launch-job skill, 2026-12-05; the seed-666 jobs excluded node03 only, before that finding).
# Caps: koyama's total <= SUBMIT_CAP (18, as the seed-666 launchers), long GPU jobs (limit >= 12 h) <= LONG_CAP (12).
set -u
cd /home/koyama/code/ST3D/tools
MODE=${1:-chain}
D=cfgs/da-ieee-access-analysis/item93
OUT=/home/koyama/data/item93
TCFG=$D/centerpoint-item93-t-ringpattern-pandaset2nuscenes.yaml
SCFG=$D/centerpoint-item93-s-ringpattern-st3d-pandaset2nuscenes-s667.yaml
EP=115
XTAG=20261207_item93_s667
REC_T=$OUT/t_p2n_s667
REC_S=$OUT/s_p2n_s667
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
RUN="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D $SIF"
LOGS=(--output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt)
DRY=${DRY:-0}
APPROVAL="this session's user approved the second seed 2026-12-07 ~01:17 JST"
ANALYSIS="ANALYSIS (the stack was composed after target-label results on these pairs)"
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
long_gpu() { squeue -u koyama -h -o "%b %l" | awk '$1 ~ /gpu/ { n = split($2, t, ":"); if ($2 ~ /-/ || (n == 3 && t[1] + 0 >= 12)) c++ } END { print c + 0 }'; }
room() {  # submissions long_gpu_jobs
  local q g; q=$(squeue -u koyama -h | wc -l); g=$(long_gpu)
  [ $((q + $1)) -le ${SUBMIT_CAP:-18} ] || { echo "koyama has $q jobs; $1 more exceed ${SUBMIT_CAP:-18}" >&2; return 2; }
  [ $((g + $2)) -le ${LONG_CAP:-12} ] || { echo "$g long GPU jobs in the queue; $2 more exceed ${LONG_CAP:-12}" >&2; return 2; }
}
show() { local n=$1; shift; printf 'WANDB_NOTES="%s" %s\n\n' "$n" "$*"; }

case $MODE in
chain)
  T='<T667>'; G='<CUT>'
  tcmd() {
    TNOTE="Item 93 (T05 §5; $APPROVAL), $ANALYSIS: P_s->N SEED 667, stage 1+2 teacher, 28034's scan-pattern thinning + LN, 115 ep; seed 667, 1 GPU x 6; the seed-667 twin of 38201 (same config and command but the seed and the extra tag)."
    TCMD=(scripts/submit.sh --partition=a6000_ada,a6000 --gres=gpu:1 --cpus-per-task=10 --mem=150G --time=1-12:00:00
          '--exclude=node[01-03]' --job-name=i93t_p2n7 scripts/run_sourceonly_2gpu.sh $TCFG $XTAG i93_t_p2n_s667 --seed 667)
  }
  gcmd() {
    GNOTE="Item 93 (T05 §5) P_s->N seed 667: cut passes of the LN teacher T667 (job $T, epoch $EP): rule B on PandaSet val through the scan pattern and rule A on nuScenes train at floor 0.0001, no W&B; the seed-667 twin of 38288"
    GCMD=(scripts/submit.sh --dependency=afterany:$T --kill-on-invalid-dep=yes --partition=a6000_ada,a6000 --gres=gpu:1
          --cpus-per-task=8 --mem=96G --time=02:00:00 '--exclude=node[01-03]' --job-name=i93cutp2n7 "${LOGS[@]}"
          --wrap="bash scripts/_item93_p2n_s667_cuts_20261207.sh $T $EP")
  }
  kcmd() {
    KNOTE="CPU only, no W&B: item 93 (T05 §5) P_s->N seed 667: cut rules, application, target dump and load checks of the LN teacher T667 (job $T; passes of job $G); the seed-667 twin of 38289"
    KCMD=(scripts/submit.sh --dependency=afterok:$G --kill-on-invalid-dep=yes --partition=a100,a6000_ada --cpus-per-task=4
          --mem=48G --time=01:00:00 '--exclude=node[01-03]' --job-name=i93chkp2n7 "${LOGS[@]}"
          --wrap="bash scripts/_item93_p2n_s667_cut_checks_20261207.sh $G")
  }
  if [ "$DRY" = 1 ]; then
    tcmd; gcmd; kcmd
    echo "# 1. T667"; show "$TNOTE" "${TCMD[*]}"
    echo "# 2. cut passes (GPU, short)"; show "$GNOTE" "${GCMD[*]}"
    echo "# 3. cut rules and checks (CPU)"; show "$KNOTE" "${KCMD[*]}"
    exit 0
  fi
  [ -e $REC_T ] && { echo "$REC_T exists: already submitted ($(cat $REC_T))" >&2; exit 1; }
  for f in $TCFG scripts/_item93_p2n_s667_cuts_20261207.sh scripts/_item93_p2n_s667_cut_checks_20261207.sh; do
    [ -f $f ] || { echo "missing $f" >&2; exit 1; }
  done
  $RUN python analysis/item93_checks.py 2>&1 | /usr/bin/grep -v " is loaded" | /usr/bin/grep -q "\[ok\] t_p2n " \
    || { echo "analysis/item93_checks.py: t_p2n does not pass against 28034" >&2; exit 1; }
  room 3 1 || exit 2
  mkdir -p $OUT
  tcmd
  T=$(WANDB_NOTES="$TNOTE" "${TCMD[@]}" < /dev/null | tee /dev/stderr | jid)
  [ -n "$T" ] || { echo "T667 not submitted" >&2; exit 3; }
  echo "$T cuts none checks none" > $REC_T
  gcmd
  G=$(WANDB_NOTES="$GNOTE" "${GCMD[@]}" < /dev/null | tee /dev/stderr | jid)
  [ -n "$G" ] || { echo "cut job not submitted (T667 $T is in; submit the cut chain by hand)" >&2; exit 3; }
  echo "$T cuts $G checks none" > $REC_T
  kcmd
  K=$(WANDB_NOTES="$KNOTE" "${KCMD[@]}" < /dev/null | tee /dev/stderr | jid)
  echo "$T cuts $G checks ${K:-none}" > $REC_T
  echo "item93 p2n s667: T667 $T, cut passes $G (afterany), checks ${K:-none} (afterok); recorded in $REC_T"
  ;;
config)
  K=$(awk '{print $5}' $REC_T 2>/dev/null)
  if [ "$DRY" = 1 ]; then echo "$RUN python analysis/item93_p2n_s667_student_cfg.py write --checks-job ${K:-<CHK>}"; exit 0; fi
  [ -e $REC_T ] || { echo "$REC_T missing: the chain is not submitted" >&2; exit 1; }
  [ -n "$K" ] && [ "$K" != none ] || { echo "no CPU check job in $REC_T" >&2; exit 1; }
  $RUN python analysis/item93_p2n_s667_student_cfg.py write --checks-job $K 2>&1 | /usr/bin/grep -v " is loaded"
  exit ${PIPESTATUS[0]}
  ;;
students)
  TJ=$(awk '{print $1}' $REC_T 2>/dev/null)
  if [ -n "$TJ" ]; then CK=$(bash analysis/ckpt_of_job.sh $TJ $EP 2>/dev/null) && CK=${CK/\/home\/koyama\/data/\/storage}; fi
  CK=${CK:-'<T667 epoch-115 checkpoint, resolved by analysis/ckpt_of_job.sh>'}
  NOTE="Item 93 (T05 §5; $APPROVAL), $ANALYSIS: P_s->N SEED 667, stage 3, teacher ${TJ:-<T667>} epoch $EP (LN, frozen, one pass), cuts rule B / rule A re-derived for it; seed 667 with --ddp_sampler_seed, 2 GPUs x 3, $EP ep"
  cmd() {  # 3a|3b
    local c=(scripts/submit.sh --partition=a6000_ada,a6000 --gres=gpu:2 --cpus-per-task=20 --mem=150G --time=1-06:00:00
             '--exclude=node[01-03]' --job-name=i93p2n${1}7 scripts/run_sourceonly_2gpu.sh $SCFG $XTAG i93_p2n_${1}_s667
             --pretrained_model $CK --pretrained_model_teacher $CK --seed 667 --ddp_sampler_seed)
    [ $1 = 3a ] && c+=(--set SELF_TRAIN.TAR.LOSS_WEIGHT 0.0)
    printf '%s\n' "${c[@]}"
  }
  if [ "$DRY" = 1 ]; then
    show "$NOTE; 3b (pseudo-label loss on), the seed-667 twin of 38403" "$(cmd 3b | tr '\n' ' ')"
    show "$NOTE; 3a (item 46's E twin of <3b667>: TAR.LOSS_WEIGHT 0.0), the seed-667 twin of 38404" "$(cmd 3a | tr '\n' ' ')"
    exit 0
  fi
  [ -e $REC_S ] && { echo "$REC_S exists: already submitted ($(cat $REC_S))" >&2; exit 1; }
  [ -n "$TJ" ] || { echo "$REC_T missing: the teacher is not submitted" >&2; exit 1; }
  bash analysis/ckpt_of_job.sh $TJ $EP > /dev/null || { echo "no epoch-$EP checkpoint of T667 $TJ" >&2; exit 1; }
  # the teacher row is read only if its log shows its config, seed 667, 1 GPU x 6 and the swap (the design's rule)
  TL=$(tr '\r' '\n' < $(ls logs/error_${TJ}_*.txt | head -1))
  for want in "cfg_file         $TCFG" "seed             667" "global batch size: 6 (6 per GPU x 1 GPU)" \
              "cfg.MODEL.NORM_SWAP.TYPE: layer" "cfg.OPTIMIZATION.NUM_EPOCHS: $EP"; do
    /usr/bin/grep -qF "$want" <<< "$TL" || { echo "T667 $TJ log lacks: $want" >&2; exit 1; }
  done
  cat logs/output_${TJ}_*.txt | tr '\r' '\n' | /usr/bin/grep -q "34 BatchNorm layers replaced" \
    || { echo "T667 $TJ output log lacks the swap line" >&2; exit 1; }
  [ -f $SCFG ] || { echo "$SCFG missing: run '$0 config' after the CPU checks" >&2; exit 1; }
  $RUN python analysis/item93_p2n_s667_student_cfg.py check 2>&1 | /usr/bin/grep -v " is loaded" | tail -1 \
    | /usr/bin/grep -q "SEED-667 STUDENT CONFIG CHECKS PASSED" \
    || { echo "analysis/item93_p2n_s667_student_cfg.py check does not pass" >&2; exit 1; }
  room 2 2 || exit 2
  mapfile -t CB < <(cmd 3b); mapfile -t CA < <(cmd 3a)
  B=$(WANDB_NOTES="$NOTE; 3b (pseudo-label loss on), the seed-667 twin of 38403" "${CB[@]}" < /dev/null | tee /dev/stderr | jid)
  [ -n "$B" ] || { echo "3b not submitted" >&2; exit 3; }
  echo "3b $B 3a none" > $REC_S
  A=$(WANDB_NOTES="$NOTE; 3a (item 46's E twin of $B: TAR.LOSS_WEIGHT 0.0), the seed-667 twin of 38404" "${CA[@]}" < /dev/null | tee /dev/stderr | jid)
  echo "3b $B 3a ${A:-none}" > $REC_S
  echo "item93 p2n s667 students: 3b $B, 3a ${A:-none} (teacher $TJ epoch $EP); recorded in $REC_S"
  ;;
*) echo "usage: $0 [chain|config|students]   (DRY=1 prints only)" >&2; exit 1;;
esac
