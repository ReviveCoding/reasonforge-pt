from dataclasses import replace

import pytest

from reasonforge.config import identity_hash
from reasonforge.curriculum import ComparisonSampler, RCACConfig, TaskEstimate
from reasonforge.orchestration.grpo_execution import (
    PreparedUniformSchedule,
    _checkpoint_prefetch_audit,
    _ConsumedPrefix,
)


def test_consumed_prefix_tracks_only_completed_groups_and_survives_rewind() -> None:
    sampler = ComparisonSampler(
        [
            TaskEstimate("a", "reasoning", p=0.4, q=0.8, u=0.5),
            TaskEstimate("b", "tool", p=0.6, q=0.9, u=0.2),
        ],
        RCACConfig(),
        mode="rcac",
        seed=17,
    )
    states = [sampler.state_dict()]
    ids = []
    for _ in range(12):
        ids.append(sampler.select(1)[0])
        states.append(sampler.state_dict())
    schedule = PreparedUniformSchedule(
        (), tuple(ids), (), 4, "schedule", "pool", 0, states[0], states[-1]
    )
    cache = _ConsumedPrefix()
    for completed in (0, 1, 6, 6, 11, 4, 9):
        saved = cache.replay(schedule, completed)
        assert saved == states[completed]
        audit = _checkpoint_prefetch_audit(1, completed, saved, states[completed + 1], "test")
        assert audit["canonical_sampler_state_hash"] == identity_hash(states[completed])
        assert audit["prefetch_ahead_selections"] == 1
        saved.clear()
    broken = replace(schedule, task_ids=("mismatched", *schedule.task_ids[1:]))
    with pytest.raises(RuntimeError, match="frozen task schedule"):
        cache.replay(broken, 9)
    with pytest.raises(RuntimeError, match="outside"):
        cache.replay(schedule, 13)
    assert cache.replay(schedule, 10) == states[10]
