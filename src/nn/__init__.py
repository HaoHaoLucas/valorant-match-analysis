"""Phase 4 sequence (Set+TCN / GRU) and Phase 5 one-layer fusion skeletons.

How a later agent should pass LightGBM OOF + sequences
-----------------------------------------------------

1. **Keys.** Align everything on ``(map_id, round_num, t)`` (same grid as
   LightGBM snapshots, including ``is_main_eval``).
2. **Sequences.** Build ``RoundSequence`` per round from the snapshot frame
   (or a compact cache). Training windows: ``train_time_indices`` (≤32 t).
   OOF windows: ``oof_time_indices`` (every ``is_main_eval`` point).
3. **Vocab.** ``load_frozen_vocabs()`` reads development ``agent_pool.json`` /
   ``weapon_pool.json``. Unseen → UNK. Do not rebuild from locked dates.
4. **Early stop.** ``plan_fold(frame, train_rows, val_rows)`` then
   ``run_inner_early_stop`` — tail is last 20% of *outer-train* dates.
   Outer val is predict-once after freeze.
5. **Full train** is GPU-tagged (``nn.train.train_sequence(mode='full')``).
   CPU: ``mode='smoke'`` only.
6. **Fusion input.** A frame with ``p_tree``, ``p_tcn`` (or ``p_gru``),
   ``y``, ``tier``, ``validation_fold``, ``series_id``. Use
   ``align_tree_and_sequence_oof`` then ``evaluate_fusion``. No second
   calibrator in development. Holdout: append-only ``holdout_manifest.jsonl``.
"""

from .config import (
    FULL_TRAIN_NOTE,
    FUSION_C,
    KEY_COLS,
    MAX_TRAIN_T_PER_ROUND,
    PARAM_BUDGET,
    WINDOW_FRAMES,
    WINDOW_MS,
)
from .fusion import (
    align_tree_and_sequence_oof,
    evaluate_fusion,
    fusion_logit,
    nested_logit_fusion,
    stratified_paired_bootstrap,
)
from .holdout import append_holdout, refuse_rebuild_split_manifest, score_holdout_once
from .models import (
    AuxTaskWeights,
    MlpSmoke,
    SetGru,
    SetTcn,
    assert_param_budget,
    build_from_pools,
    causal_conv1d,
    freeze_aux_weights_from_dev_cv,
)
from .tensors import (
    RoundSequence,
    causal_window,
    group_round_sequences,
    oof_time_indices,
    synthetic_round,
    train_time_indices,
)
from .train import (
    GpuRequiredError,
    cpu_smoke,
    plan_fold,
    run_inner_early_stop,
    train_sequence,
)
from .vocab import encode_name, load_frozen_vocabs, vocab_maps

__all__ = [
    "AuxTaskWeights",
    "FULL_TRAIN_NOTE",
    "FUSION_C",
    "GpuRequiredError",
    "KEY_COLS",
    "MAX_TRAIN_T_PER_ROUND",
    "MlpSmoke",
    "PARAM_BUDGET",
    "RoundSequence",
    "SetGru",
    "SetTcn",
    "WINDOW_FRAMES",
    "WINDOW_MS",
    "align_tree_and_sequence_oof",
    "append_holdout",
    "assert_param_budget",
    "build_from_pools",
    "causal_conv1d",
    "causal_window",
    "cpu_smoke",
    "encode_name",
    "evaluate_fusion",
    "freeze_aux_weights_from_dev_cv",
    "fusion_logit",
    "group_round_sequences",
    "load_frozen_vocabs",
    "nested_logit_fusion",
    "oof_time_indices",
    "plan_fold",
    "refuse_rebuild_split_manifest",
    "run_inner_early_stop",
    "score_holdout_once",
    "stratified_paired_bootstrap",
    "synthetic_round",
    "train_sequence",
    "train_time_indices",
    "vocab_maps",
]
