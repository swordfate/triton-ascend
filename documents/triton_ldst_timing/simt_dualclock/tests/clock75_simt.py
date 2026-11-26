"""32B variant of the 065 continuous whole-kernel timing probe (store latency target)."""
import triton
import triton.language as tl
from triton51_window import clock51


@triton.jit(do_not_specialize=["rounds"])
def clock75_simt(DATA, CHECK, TIME, rounds, READ: tl.constexpr, WARPS: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, 8)
    base = pid * 16 * 8 + lane
    tl.debug_barrier()
    start = clock51()
    base += tl.where(start != 0, 0, 1)
    for iteration in range(rounds):
        offset = base + iteration * 8
        if READ:
            values = tl.load(DATA + offset)
            tl.store(CHECK + offset, values.to(tl.int64))
        else:
            tl.store(DATA + offset, tl.full((8,), -17, tl.float32))
        tl.debug_barrier()
    tl.debug_barrier()
    end = clock51()
    lanes = tl.arange(0, 32 * WARPS)
    slot = TIME + 2 * (pid * WARPS + lanes // 32)
    tl.store(slot, end - start, mask=lanes % 32 == 0)
    tl.store(slot + 1, end, mask=lanes % 32 == 0)
