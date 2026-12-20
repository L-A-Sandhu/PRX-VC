"""Run PRX-VC checkpoint inference for the three regional datasets."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from pathlib import Path
import sys, argparse, json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"src"))
from bootstrap import ensure_artifacts

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--region", choices=["TEN","CENT","SE"])
    parser.add_argument("--device", default="auto", choices=["auto","cpu","cuda"])
    parser.add_argument("--output", type=Path, default=ROOT/"outputs/predictions")
    parser.add_argument("--checkpoint-dir", type=Path)
    args=parser.parse_args()
    ensure_artifacts()
    import numpy as np
    import torch
    from prx_vc.inference import PRXVC,REGIONS
    torch.set_num_threads(1)
    for region in ([args.region] if args.region else REGIONS):
        model=PRXVC(ROOT,region,args.device,args.checkpoint_dir)
        _,result=model.predict_test()
        out=args.output/region
        out.mkdir(parents=True,exist_ok=True)
        for key in ["prediction","truth","dcrc_prediction","gamma","residual"]:
            np.save(out/(key+".npy"),result[key])
        print(region,"inference complete",flush=True)
if __name__=="__main__":
    main()
