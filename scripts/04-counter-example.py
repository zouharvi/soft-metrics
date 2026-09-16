import torch
import argparse
import sys
from soft_chrf.compute import soft_chrf, hard_chrf_expected

def main():
    parser = argparse.ArgumentParser(description="Worst-case scenarios for soft-chrf vs hard-chrf")
    parser.add_argument('--L', type=int, default=100, help='Length of the sequences (higher L = higher gap, approaches 1.0)')
    parser.add_argument('--beta', type=float, default=2.0, help='Beta value for ChrF')
    parser.add_argument('--prob_ref', action='store_true', help='Use the worst-case for both probabilistic h and r')
    
    args = parser.parse_args()
    
    V_det = 100000 
    
    L_h = args.L
    L_r = args.L
    
    if args.prob_ref:
        print("Scenario: BOTH hypothesis and reference are PROBABILISTIC.")
        # Worst-case for both probabilistic:
        # p = 1/sqrt(L), q = 1/sqrt(L)
        p = 1.0 / (args.L ** 0.5)
        q = p
        print(f"Setting L_h = L_r = {args.L}")
        print(f"p = {p:.4f}, q = {q:.4f}")
    else:
        print("Scenario: Reference is DETERMINISTIC, Hypothesis is PROBABILISTIC.")
        # Worst-case for deterministic ref:
        # p = 1/L, q = 1.0
        p = 1.0 / args.L
        q = 1.0
        print(f"Setting L_h = L_r = {args.L}")
        print(f"p = {p:.4f}, q = {q:.4f}")

    ref = torch.zeros(L_r, V_det)
    ref[:, 0] = q
    ref[:, 1:] = (1.0 - q) / (V_det - 1)
    
    hyp = torch.zeros(L_h, V_det)
    hyp[:, 0] = p
    hyp[:, 1:] = (1.0 - p) / (V_det - 1)
    
    soft = soft_chrf(hyp, ref, clipped=True, N=1, beta=args.beta).item()
    print(f"\nEvaluating...")
    print(f"Soft ChrF: {soft:.4f}")
    
    # We reduce samples for hard_chrf if L is large to save time
    samples = 100 if args.L >= 100 else 1000
    hard = hard_chrf_expected(hyp, ref, samples=samples, clipped=True, N=1, beta=args.beta)
    
    print(f"Expected Hard ChrF: {hard:.4f}")
    print(f"Absolute Gap: {abs(soft - hard):.4f}")

if __name__ == "__main__":
    main()
