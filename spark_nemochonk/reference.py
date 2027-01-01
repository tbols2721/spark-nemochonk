"""Numerical format and synthetic planning oracles; no model or GPU runtime."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math

GIB = 1 << 30
TOTAL_PARAMS_APPROX = 95_200_000_000
ACTIVE_PARAMS_APPROX = 6_700_000_000
ROUTED_EXPERTS = 512
EXPERT_TOP_K = 10
E2M1=(0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0)


def integer(value, name, minimum=0, maximum=10**15):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer from {minimum} to {maximum}")
    return value


def decode_e8m0(code:int)->float:
    """OCP E8M0 power-of-two scale; 255 is the reserved NaN, not exponent 128."""
    integer(code,"E8M0 scale",0,254)
    return math.ldexp(1.,code-127)


def decode_e2m1(code:int)->float:
    integer(code,"E2M1 code",0,15)
    return math.copysign(E2M1[code&7],-1 if code&8 else 1)


def decode_mxfp4_block(packed:bytes,scale_code:int)->tuple[float,...]:
    """32 linear E2M1 elements, low nibble first, one E8M0 scale (not a GGUF parser)."""
    if type(packed) is not bytes or len(packed)!=16:raise ValueError("expected exactly 16 packed bytes")
    scale=decode_e8m0(scale_code)
    return tuple(scale*decode_e2m1(code) for byte in packed for code in (byte&15,byte>>4))


def mxfp4_dot(a:bytes,b:bytes,a_scale:int,b_scale:int)->float:
    return math.fsum(x*y for x,y in zip(decode_mxfp4_block(a,a_scale),decode_mxfp4_block(b,b_scale),strict=True))


def mxfp4_payload(params:int)->int:
    integer(params,"MXFP4 parameters",0,10**13)
    return ((params+31)//32)*17  # 16 packed bytes + 1 scale per aggregate block


@dataclass(frozen=True)
class Plan:
    variant:str
    context:int
    sequences:int
    mxfp4_params:int
    bf16_params:int
    target_weight_bytes:int
    target_kv_bytes:int
    target_fixed_state_bytes:int
    explicit_extra_bytes:int
    external_draft_bytes:int
    modeled_total_bytes:int
    budget_bytes:int
    remaining_modeled_bytes:int
    assumptions:str="Synthetic payload estimate; explicit hypothetical cache/state coefficients; no hardware, checkpoint, or throughput measurement."
    def report(self):
        value=asdict(self)
        value['modeled_total_gib']=self.modeled_total_bytes/GIB
        value['within_modeled_budget']=self.remaining_modeled_bytes>=0
        return value


def plan(variant:str,*,context:int,sequences:int,mxfp4_params:int,bf16_params:int,
         kv_bytes_per_token:int,fixed_state_bytes_per_sequence:int,extra_bytes:int=0,
         external_draft_bytes:int=0,budget_bytes:int=128*GIB)->Plan:
    if variant not in ('mxfp4-mtp','mxfp4-dflash2'):raise ValueError('unknown variant')
    integer(context,'context',1,1_048_576);integer(sequences,'sequences',1,4096)
    integer(mxfp4_params,'MXFP4 parameters',1,10**13);integer(bf16_params,'BF16 parameters',0,10**13)
    # Do not silently infer dense KV geometry from a sparse/recurrent hybrid model.
    integer(kv_bytes_per_token,'KV bytes per token',0,10**9)
    integer(fixed_state_bytes_per_sequence,'fixed state bytes',0,10**15)
    integer(extra_bytes,'extra bytes');integer(external_draft_bytes,'external draft bytes');integer(budget_bytes,'budget bytes',1)
    if variant=='mxfp4-mtp' and external_draft_bytes:raise ValueError('MTP baseline cannot include an external DFlash draft')
    if variant=='mxfp4-dflash2' and not external_draft_bytes:raise ValueError('DFlash-2 scenario requires positive external draft bytes')
    weights=mxfp4_payload(mxfp4_params)+bf16_params*2
    kv=kv_bytes_per_token*context*sequences;fixed=fixed_state_bytes_per_sequence*sequences
    total=weights+kv+fixed+extra_bytes+external_draft_bytes
    return Plan(variant,context,sequences,mxfp4_params,bf16_params,weights,kv,fixed,extra_bytes,external_draft_bytes,total,budget_bytes,budget_bytes-total)


def greedy_verify(proposed:list[int],target:list[int])->dict:
    """Greedy prefix toy oracle; target[i] is the verifier's next token conditional on accepted prefix.

    Target includes one additional token for all-accepted case. It must not be
    treated as sampling-distribution correction or a real MTP/DFlash engine.
    """
    if not isinstance(proposed,(tuple,list)) or not isinstance(target,(tuple,list)) or not 0<=len(proposed)<=64 or len(target)!=len(proposed)+1:
        raise ValueError('target must contain one more token than a proposal of at most 64 tokens')
    for tok in (*proposed,*target):integer(tok,'token ID',0,2**31-1)
    k=0
    while k<len(proposed) and proposed[k]==target[k]:k+=1
    committed=list(proposed[:k])+[target[k]]
    return {'kind':'synthetic greedy prefix oracle','accepted_prefix':k,'proposed_tokens':len(proposed),
            'discarded_proposals':len(proposed)-k,'next_target_token':target[k],'bonus_if_all_accepted':k==len(proposed),'committed_tokens':committed}


def expected_round(probabilities:list[float],draft_ms:float,verify_ms:float,baseline_token_ms:float)->dict:
    """Expected accepted prefix from conditional probabilities; no measured speed."""
    if not isinstance(probabilities,(list,tuple)) or not 0<=len(probabilities)<=64:
        raise ValueError('provide at most 64 conditional probabilities')
    def finite(value,label,minimum,maximum):
        if type(value) not in (int,float) or not math.isfinite(value) or not minimum<=value<=maximum:raise ValueError(f'invalid {label}')
        return float(value)
    product=1.;accepted=0.
    for p in probabilities:product*=finite(p,'acceptance probability',0,1);accepted+=product
    draft=finite(draft_ms,'draft cost',0,10**9);verify=finite(verify_ms,'verification cost',1e-9,10**9)
    baseline=finite(baseline_token_ms,'baseline cost',1e-9,10**9)
    committed=1.+accepted;cost=draft+verify
    return {'kind':'synthetic conditional acceptance scenario','expected_accepted_prefix':accepted,
            'expected_committed_tokens':committed,'expected_ms_per_committed_token':cost/committed,
            'hypothetical_speed_ratio':baseline*committed/cost}


def route_top_k(scores:list[float],k:int)->tuple[int,...]:
    """Synthetic deterministic top-k selection, not NemoChonk's actual router."""
    if not isinstance(scores,(tuple,list)) or not 1<=len(scores)<=ROUTED_EXPERTS:raise ValueError('invalid scores length')
    integer(k,'top-k',1,len(scores))
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in scores):raise ValueError('scores must be finite')
    return tuple(sorted(range(len(scores)),key=lambda i:(-scores[i],i))[:k])
