from __future__ import annotations
import argparse
import json
from .reference import GIB,decode_mxfp4_block,expected_round,greedy_verify,plan,route_top_k


def seq(value,convert):
    return [] if value=='' else [convert(x) for x in value.split(',')]

def main(argv=None):
    p=argparse.ArgumentParser(description='NemoChonk Nano CPU-only synthetic planning and numerical oracles')
    s=p.add_subparsers(dest='cmd',required=True)
    a=s.add_parser('plan')
    a.add_argument('--variant',choices=('mxfp4-mtp','mxfp4-dflash2'),required=True)
    a.add_argument('--context',type=int,required=True);a.add_argument('--sequences',type=int,default=1)
    for field in ('mxfp4-params','bf16-params','kv-bytes-per-token','fixed-state-bytes-per-sequence'):
        a.add_argument('--'+field,type=int,required=True)
    a.add_argument('--extra-bytes',type=int,default=0);a.add_argument('--external-draft-bytes',type=int,default=0);a.add_argument('--budget-gib',type=int,default=128)
    a=s.add_parser('verify');a.add_argument('--proposal',required=True);a.add_argument('--target',required=True)
    a=s.add_parser('expected-round');a.add_argument('--probabilities',required=True);a.add_argument('--draft-ms',type=float,required=True);a.add_argument('--verify-ms',type=float,required=True);a.add_argument('--baseline-token-ms',type=float,required=True)
    a=s.add_parser('mxfp4-block');a.add_argument('packed_hex');a.add_argument('scale',type=lambda v:int(v,0))
    a=s.add_parser('route');a.add_argument('--scores',required=True);a.add_argument('--top-k',type=int,required=True)
    args=p.parse_args(argv)
    try:
        match args.cmd:
            case 'plan': result=plan(args.variant,context=args.context,sequences=args.sequences,mxfp4_params=args.mxfp4_params,bf16_params=args.bf16_params,kv_bytes_per_token=args.kv_bytes_per_token,fixed_state_bytes_per_sequence=args.fixed_state_bytes_per_sequence,extra_bytes=args.extra_bytes,external_draft_bytes=args.external_draft_bytes,budget_bytes=args.budget_gib*GIB).report()
            case 'verify':result=greedy_verify(seq(args.proposal,int),seq(args.target,int))
            case 'expected-round':result=expected_round(seq(args.probabilities,float),args.draft_ms,args.verify_ms,args.baseline_token_ms)
            case 'mxfp4-block':
                if len(args.packed_hex)!=32 or any(c not in '0123456789abcdefABCDEF' for c in args.packed_hex):raise ValueError('expected exactly 32 hex characters')
                result={'kind':'CPU reference','decoded':decode_mxfp4_block(bytes.fromhex(args.packed_hex),args.scale)}
            case 'route':result={'kind':'synthetic top-k oracle','selected':route_top_k(seq(args.scores,float),args.top_k)}
        print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
    except (ValueError, OverflowError) as exc:p.error(str(exc))

if __name__=='__main__':main()
