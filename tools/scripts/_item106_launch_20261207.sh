#!/usr/bin/env bash
# Item 106 (ANALYSIS; experiments_md 20261003_05 §5 item 106, Fig. 4's N->W residual path rebuilt on the A4 run, design
# fixed 2026-12-07 00:33 JST before any number): one training row (MB, MB-FP or X = PL-GT) on one seed's A4 run M, plus its
# chained single-GPU epoch-20 Waymo rescore (afterany; ckpt_of_job.sh fails loudly without the checkpoint).
# Copy of logs/plmatch_20261028/launch_plmatch.sh (30992 / 30994, and 30904's flags) with this item's configs, M, init,
# tags and notes. M's recipe is kept: 2 GPUs x 3, per-GPU BN (29511 ran sync_bn False), so NO --sync_bn; seed 666 is the
# first seed and 29511 ran without --ddp_sampler_seed, so none here either.
# The rescore is kept on a6000-class GPUs (no rtx8000): M's own rescore 29512 ran on a6000_ada, and an rtx8000 rescore
# reads ~0.1 AP off (memory index; T05 §5 item 46).
# Refuses to submit unless the seed's label files and checks exist (analysis/item106_prep.py build / check / xcheck /
# cfgdiff) and cfgdiff and xcheck read PASS.
# Usage, from ST3D/tools:  [DRY=1] bash scripts/_item106_launch_20261207.sh <mb|mbfp|plgt> <seed> [extra --exclude nodes]
set -euo pipefail
cd /home/koyama/code/ST3D/tools
ROW=${1:?row: mb, mbfp or plgt}
SEED=${2:?seed: 666 (667 once its M exists)}
EXTRA_EXCL=${3:-}
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
if [ "${DRY:-0}" = 1 ]; then
  submit() { echo "DRY: EST_H=${EST_H:-} scripts/submit.sh $*" >&2; echo "DRY: WANDB_NOTES=$WANDB_NOTES (${#WANDB_NOTES} chars)" >&2; echo "submitted job 90001: (dry)"; }
else
  # Slurm caps --comment at 1,024 bytes; submit.sh puts the whole note there, a later --comment wins. W&B keeps the full note.
  submit() { scripts/submit.sh --comment="${WANDB_NOTES:0:900}" "$@"; }
fi
case $SEED in
  666) M=29511; MW=emkcgj5y; MCOMMIT=fbb2803
       INIT=/storage/wandb/run-20261017_221151-dladrdz3/files/ckpt/checkpoint_epoch_20.pth   # 29354 epoch 20, as 29511
       SEEDFLAGS="--seed 666"; S=6 ;;
  # 667: M = the A4 seed-667 student (item 101 stage 3; teacher 38469 epoch 20); fill M, MW, MCOMMIT, INIT (38469's epoch-20
  # checkpoint), SEEDFLAGS="--seed 667 --ddp_sampler_seed" (per-GPU BN, as that student), S=7, once its labels exist and
  # item106_prep.SEEDS[667] and the three s667 configs are written.
  *) echo "seed $SEED: M is not recorded here yet" >&2; exit 2 ;;
esac
D=/home/koyama/data/item106/s$SEED
for f in build_stats.json checks.json xcheck.json cfgdiff.json epoch0_expected.json; do
  [ -s $D/$f ] || { echo "missing $D/$f: run analysis/item106_prep.py build / check / xcheck / cfgdiff / epoch0 $SEED first" >&2; exit 2; }
done
python3 - "$D" <<'EOF' || { echo "checks do not read PASS" >&2; exit 2; }
import json, sys
d = sys.argv[1]
c, x = json.load(open(d + '/cfgdiff.json')), json.load(open(d + '/xcheck.json'))
bad = [] if c['PASS'] is True else ['cfgdiff']
bad += [k for k, v in x['PASS'].items() if v is not True]
print('gate: cfgdiff PASS=%s; xcheck %s' % (c['PASS'], x['PASS']), file=sys.stderr)
sys.exit(1 if bad else 0)
EOF
# counts for the note, read from the files' own build stats (never typed by hand)
IFS='|' read -r MBC FPC IGN GTR CARRATE < <(python3 - "$D" <<'EOF'
import json, sys
b = json.load(open(sys.argv[1] + '/build_stats.json'))
f = lambda v: ' / '.join('{:,}'.format(int(x)) for x in v)
c, r = b['counts'], b['match_rates']['Car']
print('|'.join([f(c['mb']['positive']), f(c['mbfp']['positive']), f(c['mb']['ignore']), f(c['mb']['gt_replaced']),
                '%.3f of positives / %.3f of GT' % (r['positive_match_rate'], r['gt_match_rate'])]))
EOF
)
GTC=$(python3 -c "import json; m=json.load(open('/home/koyama/data/item106/plgt_a4_waymo_train_si10_shiftz-0.044.pkl.stats.json')); print(' / '.join('{:,}'.format(m['counts'][k]) for k in ('Car','Pedestrian','Cyclist')))")
COMMON="M = $M (W&B $MW; A4 stage 3, nuScenes -> Waymo, accumulation at the processing-rule depths, frozen-teacher pseudo-labelling; teacher and init 29354 epoch 20; 2 GPUs x 3, per-GPU BN, seed $SEED, 20 epochs, PROG_AUG; code $MCOMMIT) with ONE change: its frozen target labels. Start: M's stored epoch-0 pseudo-labels (ps_label_e0.pkl, 15,809 Waymo TRAIN frames at SAMPLED_INTERVAL 10). Matching as item 23 (30992): per frame and class, positives only, one-to-one, greedy by score, BEV IoU >= 0.5 against Waymo TRAIN GT through PL-GT's filters in M's loader frame (target SHIFT_COOR z -0.044); the ignore band is never matched; Car match rate $CARRATE."
READING="Design T05 §5 item 106 fixed 2026-12-07 00:33 JST before any number. Waymo TRAIN labels shape the training targets: ANALYSIS, never a method row, never feeds a method value. Reading (Car BEV AP_R40 IoU 0.7, Waymo val interval 5, epoch 20, two-seed means with each seed beside, item 99's two-seed rule against the 2-AP resolution): G = MB - M, F = MB-FP - MB, U = X - MB-FP, Proc. = O_f - X, fr. = O - O_f (O_f 30931 / 31001 and O 27179 reused). Files and checks: analysis/item106_prep.py, /home/koyama/data/item106/s$SEED."
case $ROW in
  mb)   NAME=MB; JN=i106mb$S; CFGROW=mb
        CHANGE="MB: every matched POSITIVE takes its GT box (centre, size, heading) and keeps its class and score; unmatched positives unchanged; unmatched GT NOT added; ignore band unchanged (positives $MBC, of which GT-replaced $GTR; ignore $IGN)."
        NOTE="ANALYSIS item 106 $NAME (Waymo TRAIN labels used to build frozen pseudo-labels, PL-MATCH path; never a method). $CHANGE $COMMON $READING" ;;
  mbfp) NAME=MB-FP; JN=i106fp$S; CFGROW=mbfp
        CHANGE="MB-FP: MB plus every UNMATCHED positive removed; ignore band unchanged (positives = GT-replaced $FPC; ignore $IGN)."
        NOTE="ANALYSIS item 106 $NAME (Waymo TRAIN labels used to build frozen pseudo-labels, PL-MATCH path; never a method). $CHANGE $COMMON $READING" ;;
  plgt) NAME=X; JN=i106x$S; CFGROW=plgt
        NOTE="ANALYSIS item 106 X = PL-GT (Waymo TRAIN ground truth as frozen pseudo-labels; never a method). M = $M (W&B $MW; A4 stage 3; teacher and init 29354 epoch 20; 2 GPUs x 3, per-GPU BN, seed $SEED, 20 epochs, PROG_AUG; code $MCOMMIT) with ONE change: the target pseudo-labels are the Waymo TRAIN ground truth of the same 15,809 frames (SAMPLED_INTERVAL 10), written once and frozen in M's loader frame (target SHIFT_COOR z -0.044; Car / Ped / Cyc $GTC; score 1.0; no ignore band; the oracle's filters: stored point count >= 1, Sign dropped, range online), served through 30904's PL-GT path. $READING" ;;
  *) echo "row must be mb, mbfp or plgt" >&2; exit 2 ;;
esac
CFG=cfgs/da-ieee-access-analysis/item106/centerpoint-item106-$CFGROW-s$SEED.yaml
[ -f "$CFG" ] || { echo "no $CFG" >&2; exit 2; }
TAG=item106_${CFGROW}_s$SEED
# 29511: 19:01:00 on 2 GPUs (node04, a6000_ada, 20 CPUs) -> EST_H 38 one-GPU hours (2 GPUs); --time 36 h = 1.9 x 19:01,
# the limit 30904 / 30992 had; 28 CPUs and 150G as 30904 / 30992 (30902 was loader-bound at 20 CPUs).
J1=$(EST_H=38 WANDB_NOTES="$NOTE" submit --partition=a6000_ada,a6000,rtx8000 --mem=150G --cpus-per-task=28 --time=1-12:00:00 \
      --exclude=node01,node03,node13,node61${EXTRA_EXCL:+,$EXTRA_EXCL} --job-name=$JN scripts/run_sourceonly_2gpu.sh "$CFG" $TAG \
      ${TAG}_nuscenes2waymo --pretrained_model "$INIT" --pretrained_model_teacher "$INIT" $SEEDFLAGS | tee /dev/stderr | jid)
[ -n "$J1" ] || { echo "no job id for the training row" >&2; exit 2; }
J2=$(WANDB_NOTES="ANALYSIS item 106 $NAME, seed $SEED: single-GPU rescore of $J1 epoch 20 on Waymo val (interval 5), as 29512 rescored M = $M and 30993 rescored 30992 (eval_checkpoint.sh, same config), writing result.pkl for T05 §5 item 106's reading. Waymo TRAIN labels shaped the training targets of $J1: analysis, never a method." \
      submit --dependency=afterany:$J1 --kill-on-invalid-dep=yes --partition=a6000_ada,a6000 --gres=gpu:1 \
      --cpus-per-task=8 --mem=64G --time=01:30:00 --exclude=node01 --job-name=ev${JN} \
      --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
      --wrap="set -e; C=\$(bash analysis/ckpt_of_job.sh $J1 20); bash analysis/eval_checkpoint.sh $CFG \$C waymo_ep20 $TAG" | tee /dev/stderr | jid)
echo "training $J1, rescore $J2"
