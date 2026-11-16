# Winprob preprocessing audit

- Catalog unique maps: 1256
- Catalog duplicate map_ids: ['231-m2']
- Usable rounds: 26572 (train 23244, china 3328, vct 15907, vcl 10665)
- Dropped illegal rounds: 39
- winType timeExpired kept: 804
- Rounds with playerStates ID count != 10: 280
- Maps whose roster has 11 IDs: 20
- All maps have 10 agents: True
- freezetimeEndT > 40s (original, before clock normalize): 6338
- freeze max_ms original: 2433929.0 (855-m1 r1)
- Pre-round idle/pause ms removed: 596409706.0
- Rounds snapped freeze down to 45s: 5775
- freeze > 45s after normalize: 0

## Dropped rounds

- `102-m1` round 16: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `102-m1` round 17: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `102-m1` round 18: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `102-m1` round 19: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `102-m1` round 20: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `102-m1` round 21: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `111-m2` round 24: attacker_not_ab, missing_freezetimeEndT
- `124-m2` round 18: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `206-m1` round 17: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `206-m1` round 18: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `206-m1` round 19: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `206-m1` round 20: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `206-m1` round 21: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `206-m2` round 22: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `325-m5` round 17: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `325-m5` round 18: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `325-m5` round 19: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `325-m5` round 20: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `325-m5` round 21: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `325-m5` round 22: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `325-m5` round 23: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `325-m5` round 24: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `385-m1` round 16: winner_not_ab, attacker_not_ab, winType_null
- `385-m1` round 17: winner_not_ab, winType_null
- `385-m2` round 10: attacker_not_ab, missing_freezetimeEndT
- `385-m2` round 11: winner_not_ab, winType_null
- `385-m2` round 20: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `385-m2` round 21: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `507-m3` round 19: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `507-m3` round 20: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `507-m3` round 21: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `507-m3` round 22: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `507-m3` round 23: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `518-m1` round 10: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `518-m1` round 11: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `518-m1` round 12: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `518-m1` round 13: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `518-m1` round 14: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null
- `82-m1` round 17: winner_not_ab, attacker_not_ab, missing_freezetimeEndT, winType_null

## Notes

- Active players are `agents.keys()` (10). Extra roster/playerStates IDs are treated as subs and ignored.
- `timeExpired` is a valid label, not an illegal round.
- Pre-round motionless pause is collapsed; remaining freeze longer than 45s is snapped down to 45s. Normal ~28.5s buy phases are not padded up.
- Mid-round pauses after freeze are not removed.
- Ability remaining charges come from `playerStates.abilities` at time t. Cooldowns use a versioned static table, never this match's future casts.
- Bomb-site and spawn coordinates are frozen map metadata, not plants from the current replay.
