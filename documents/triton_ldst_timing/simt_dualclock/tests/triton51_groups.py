"""Real Triton independent arrays, overlapping addresses, and per-iteration streams."""
import triton
import triton.language as tl
from triton51_window import clock51


@triton.jit
def _group51_step(X0,X1,X2,X3,Y0,Y1,Y2,Y3,CHECK,addr,caddr,keep,
                  BLOCK:tl.constexpr,READS:tl.constexpr,WRITES:tl.constexpr,
                  STRIDE:tl.constexpr,OUTER:tl.constexpr,INDEPENDENT:tl.constexpr,
                  ORDER:tl.constexpr,MASK:tl.constexpr):
    inputs=(X0,X1,X2,X3)
    outputs=(Y0,Y1,Y2,Y3)
    values=()
    for i in tl.static_range(READS):
        if INDEPENDENT:
            x=inputs[i%4]+addr+(i//4)*4*STRIDE
        else:
            x=X0+addr+i*STRIDE
        if MASK:
            value=tl.load(x,keep,other=0)
        else:
            value=tl.load(x)
        values+=(value,)
    if ORDER=='fenced' or ORDER=='value':
        tl.debug_barrier()
    for j in tl.static_range(WRITES):
        if OUTER>=0:
            y=X0+addr+j*STRIDE+OUTER
        elif INDEPENDENT:
            y=outputs[j%4]+addr+(j//4)*4*STRIDE
        else:
            y=Y0+addr+j*STRIDE
        if ORDER=='sum':
            value=values[0]
            for k in tl.static_range(1,READS):
                value=value+values[k]
        elif ORDER=='value' or ORDER=='value_unfenced':
            value=values[j%READS]
        else:
            value=tl.full((BLOCK,),-17,Y0.dtype.element_ty)
        if MASK:
            tl.store(y,value,keep)
        else:
            tl.store(y,value)
    for i in tl.static_range(READS):
        tl.store(CHECK+caddr+i*BLOCK,values[i])


@triton.jit(do_not_specialize=['rounds','valid'])
def group51(X0,X1,X2,X3,Y0,Y1,Y2,Y3,CHECK,TIME,rounds,valid,
            BLOCK:tl.constexpr,READS:tl.constexpr,WRITES:tl.constexpr,
            STRIDE:tl.constexpr,OUTER:tl.constexpr,PITCH:tl.constexpr,STEP:tl.constexpr,
            INDEPENDENT:tl.constexpr,ORDER:tl.constexpr,MASK:tl.constexpr,LOOP:tl.constexpr,
            SIMD:tl.constexpr,STATIC_VALID:tl.constexpr=0,STAMP_WARPS:tl.constexpr=0,ITER_BARRIER:tl.constexpr=True):
    if STATIC_VALID>0:
        valid=STATIC_VALID
    pid=tl.program_id(0)
    lane=tl.arange(0,BLOCK)
    addr=pid*PITCH+lane
    # Compute the predicate outside the window, including for all loop iterations.
    # Code generation may reschedule it; check the final instruction order before fitting.
    keep=lane<valid if MASK else None
    tl.debug_barrier()
    start=tl.full((),37013,tl.int64) if SIMD else clock51()
    if not SIMD:
        addr+=tl.where(start!=0,0,1)
    if LOOP:
        for i in range(rounds):
            caddr=(pid*rounds+i)*READS*BLOCK+lane
            _group51_step(X0,X1,X2,X3,Y0,Y1,Y2,Y3,CHECK,addr+i*STEP,caddr,keep,
                          BLOCK,READS,WRITES,STRIDE,OUTER,INDEPENDENT,ORDER,MASK)
            if ITER_BARRIER:
                tl.debug_barrier()
    else:
        _group51_step(X0,X1,X2,X3,Y0,Y1,Y2,Y3,CHECK,addr,pid*READS*BLOCK+lane,keep,
                      BLOCK,READS,WRITES,STRIDE,OUTER,INDEPENDENT,ORDER,MASK)
    tl.debug_barrier()
    stop=tl.full((),37019,tl.int64) if SIMD else clock51()
    if SIMD:
        tl.store(TIME+pid*16,start)
        tl.store(TIME+pid*16+1,stop)
    elif STAMP_WARPS:
        stamp_lane=tl.arange(0,32*STAMP_WARPS)
        stamp_base=TIME+pid*(2*STAMP_WARPS)+2*(stamp_lane//32)
        # Both writes depend on the closing clock so neither can move into the window.
        tl.store(stamp_base,stop-start,mask=stamp_lane%32==0)
        tl.store(stamp_base+1,stop,mask=stamp_lane%32==0)
    else:
        tl.store(TIME+pid*16,stop-start)
