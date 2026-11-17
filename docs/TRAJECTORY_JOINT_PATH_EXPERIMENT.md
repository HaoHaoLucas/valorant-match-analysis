# Joint trajectory candidate experiment

The offline `src.vod_enrichment.trajectory_joint_path` command emits reversible
position patches for existing ambiguous group/prior states. It keeps every native
timestamp and player slot. No observation, life state, identity, source category,
group membership or uncertainty geometry is changed or promoted.

Policy fixed before the six-round run: windows at most 10 seconds, adjacent PTS
at most 300 ms apart, entry and exit assigned observed/tracked positions with an
explicit alive life segment and no identity candidates. Death, life changes,
round changes, invalid view/registration, cuts and missing positions break the
window. All observed/tracked and other non-target positions are singleton layers.

Candidate layers contain the baseline, existing occlusion anchor alternatives,
and the entry/exit linear proposal projected separately into each existing local
region. Full-map or regions spanning 40 percent or more in either dimension do
not authorize changes. Separate regions stay separate. The proposal is inferred
geometry rather than new visual evidence. Viterbi minimizes unary baseline
displacement (0.03 times squared distance capped at 100), existing alternative
preference (0.1 times cost), projection proposal cost 0.05, and adjacent velocity
cost (squared speed / 12 squared, capped at 4). No maximum movement speed, map
topology or navmesh is assumed. Capped costs allow jumps without fabricating a
smooth route. Tie breaking favors the original baseline.

One preregistered ablation sets temporal weight to zero; its baseline-favoring
unary demonstrates whether temporal evidence actually caused each change. It
is intentionally not a second tuned parameter search. Policy and module hashes,
all input hashes, changed-cell provenance and output hashes are recorded. The
optimizer consumes only display reconstructions, never reference coordinates.
Existing summary error snippets were incidentally printed during schema discovery;
this is exposed development evidence and no blind-evaluation claim is made.

Run using `python -m src.vod_enrichment.trajectory_joint_path --input-root INPUT
--output OUTPUT`. Output must be fresh; patch files are opened exclusively.
`patches.jsonl` and `ablation-no-temporal.jsonl` follow the common evaluator schema.
Missing patches mean unchanged baseline. The manifest audits every input slot,
eligible window and candidate/changed-cell count. Sparse patches make unchanged
coverage and exact PTS preservation independently verifiable.
