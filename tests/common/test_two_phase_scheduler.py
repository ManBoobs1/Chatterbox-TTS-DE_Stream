import asyncio
import pytest
from chatterbox_vllm.common.scheduling.two_phase_scheduler import TwoPhaseScheduler


@pytest.mark.asyncio
async def test_scheduler_yields_outputs_in_sequence_order():
    sched = TwoPhaseScheduler(second_phase_concurrency=4)
    await sched.start()

    async def first_phase(inputs):
        # three parallel segments, each carries its index
        return {"parallel_inputs": [{"idx": i} for i in range(3)]}

    async def second_phase(gen_input):
        idx = gen_input["idx"]
        # later segments "finish" sooner to prove ordering is by sequence, not time
        await asyncio.sleep(0.02 * (3 - idx))
        yield f"seg{idx}-a"
        yield f"seg{idx}-b"

    out = []
    async for item in sched.run(
        inputs=None,
        first_phase_fn=first_phase,
        second_phase_fn=second_phase,
        request_id="t1",
    ):
        out.append(item)

    assert out == ["seg0-a", "seg0-b", "seg1-a", "seg1-b", "seg2-a", "seg2-b"]
    await sched.shutdown()


@pytest.mark.asyncio
async def test_scheduler_admits_up_to_concurrency_requests_at_once():
    """Contract: with second_phase_concurrency=N, up to N requests are processed
    concurrently (not serialized). Regression guard for the admission cap that
    starved vLLM continuous batching when this was hard-wired to 2."""
    N = 4
    sched = TwoPhaseScheduler(second_phase_concurrency=N)
    await sched.start()
    peak = [0]

    async def first_phase(inp):
        return {"parallel_inputs": [{"id": inp}]}

    async def second_phase(gen_input):
        # Observe how many generators are concurrently in-flight while "working".
        peak[0] = max(peak[0], sched.active_generator_count)
        await asyncio.sleep(0.1)
        yield f"out{gen_input['id']}"

    async def run_one(i):
        out = []
        async for x in sched.run(inputs=i, request_id=f"r{i}",
                                 first_phase_fn=first_phase, second_phase_fn=second_phase):
            out.append(x)
        return out

    results = await asyncio.gather(*[run_one(i) for i in range(8)])
    assert all(len(r) == 1 for r in results)         # all 8 requests completed
    assert peak[0] == N                              # exactly N ran at once, not 1
    await sched.shutdown()
