"""Run PRX-VC checkpoints and generate Chapter 5 result artifacts."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import argparse,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from bootstrap import ensure_artifacts
from prx_vc.inference import PRXVC
from prx_vc.reporting import build

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='auto',choices=['auto','cpu','cuda'])
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/Results_Final')
    parser.add_argument('--checkpoint-dir',type=Path)
    args=parser.parse_args()
    ensure_artifacts(ROOT)
    results={}
    for region in ('TEN','CENT','SE'):
        print(f'Running {region}',flush=True)
        model=PRXVC(ROOT,region,args.device,args.checkpoint_dir)
        _,results[region]=model.predict_test()
        destination=args.output/'predictions'/region;destination.mkdir(parents=True,exist_ok=True)
        for key in ('prediction','truth','dcrc_prediction','gamma','residual'):
            np.save(destination/(key+'.npy'),results[region][key])
    report=build(ROOT,args.output,results)
    for region,entry in report.items():
        values=entry['metrics']
        print(f'{region}: RMSE {values["RMSE"]:.2f} MW; NRMSE {values["NRMSE_percent"]:.4f}%')
    print('Verification passed. Results: '+str(args.output),flush=True)
if __name__=='__main__':main()
