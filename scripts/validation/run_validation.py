import argparse, subprocess, sys, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_DEEPONET = HERE / "results_deeponet"
RESULTS_PINN = HERE / "results_pinn"


def run(cmd):
    print("\n>>> " + " ".join(str(c) for c in cmd))
    return subprocess.call([sys.executable] + cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", default=None, help="PDEBench 1D_diff-react_*.h5")
    ap.add_argument("--deeponet", default=None)
    ap.add_argument("--pinn", default=None)
    ap.add_argument("--skip-deeponet", action="store_true")
    ap.add_argument("--skip-pinn", action="store_true")
    args = ap.parse_args()

    if not args.skip_pinn:
        cmd = [str(HERE / "validate_pinn_reaction.py")]
        pinn_path = args.pinn or str(HERE.parent / "pinn" / "all.py")
        cmd += ["--pinn", pinn_path]
        run(cmd)

    if not args.skip_deeponet:
        cmd = [str(HERE / "validate_deeponet_pdebench.py")]
        if args.h5:
            cmd += ["--h5", args.h5]   # else the script auto-downloads to ./data/
        deeponet_path = args.deeponet or str(HERE.parent / "deeponet" / "all.py")
        cmd += ["--deeponet", deeponet_path]
        run(cmd)

    # combined table 
    print("EXTERNAL-BENCHMARK VALIDATION SUMMARY")
    rows = []
    dp = RESULTS_DEEPONET / "deeponet_pdebench_validation.json"
    pn = RESULTS_PINN / "pinn_reaction_validation.json"
    if dp.exists():
        d = json.load(open(dp))
        base = d["pdebench_baselines_nRMSE"]
        rows.append(("DeepONet", "PDEBench 1D diff-react", "nRMSE",
                     f"{d['nRMSE']:.4f}",
                     f"FNO {base['FNO']} / U-Net {base['U-Net']} / PINN {base['PINN']}"))
    if pn.exists():
        d = json.load(open(pn))
        rows.append(("PINN", "DeepXDE reaction-diffusion", "RMSE",
                     f"{d['RMSE_all']:.4f}",
                     f"{d['deepxde_pinn_baseline_RMSE']}"))
    if not rows:
        print("  (no result files found yet)")
    else:
        print(f"{'Model':<10}{'Dataset':<26}{'Metric':<8}"
              f"{'Mine':<10}{'Published baseline'}")
        for r in rows:
            print(f"  {r[0]:<10}{r[1]:<26}{r[2]:<8}{r[3]:<10}{r[4]}")
    print("Outputs in:", RESULTS_DEEPONET, "and", RESULTS_PINN)


if __name__ == "__main__":
    main()