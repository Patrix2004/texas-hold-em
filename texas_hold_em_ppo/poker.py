"""Standalone checkpoint evaluation: python -m texas_hold_em_ppo.poker MODEL."""
import argparse
import json
import torch
from .agents.ppo_agent import PPOAgent
from .evaluation import evaluate_against
from .training import seeded_baseline
from .utils import BASELINES

def main():
    p=argparse.ArgumentParser(); p.add_argument('checkpoint'); p.add_argument('--hands',type=int,default=200); p.add_argument('--deterministic',action='store_true'); args=p.parse_args()
    if args.hands<1: p.error('--hands must be positive')
    torch.set_num_threads(1); torch.manual_seed(100000)
    agent=PPOAgent.load(args.checkpoint,deterministic=args.deterministic)
    opponents={n:seeded_baseline(n,10000+i) for i,n in enumerate(BASELINES)}
    print(json.dumps({n:r.summary() for n,r in evaluate_against(agent,opponents,args.hands,agent_name='ppo').items()},indent=2))

if __name__=='__main__': main()
