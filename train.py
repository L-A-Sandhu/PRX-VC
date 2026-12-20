"""Train the proposed PRX-VC model with its released configuration."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from bootstrap import ensure_artifacts
from prx_vc.training import train_region

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--region',choices=['TEN','CENT','SE','all'],default='all')
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--output',type=Path,default=ROOT/'training_runs/staged')
    parser.add_argument('--stage',choices=['all','gate'],default='all',help='all fits every stage; gate uses supplied fixed backbone, DCRC and cross-fit forecasts')
    parser.add_argument('--max-epochs',type=int,help='optional context/gate budget for integration checks')
    args=parser.parse_args();ensure_artifacts(ROOT)
    for region in (['TEN','CENT','SE'] if args.region=='all' else [args.region]):
        train_region(ROOT,region,args.output,args.device,args.stage,args.max_epochs)
if __name__=='__main__':main()
