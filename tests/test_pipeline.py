"""Functional checks for causal correction and deterministic inference."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import sys,unittest
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from prx_vc.models import DCRC,VCMG
from prx_vc.inference import gate_state_features
from prx_vc.training import fit_backbone,fit_residual,fit_context,fit_gate
from prr_edrvfl_core import PRREDRVFL

class PipelineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(42)

    def test_dilated_filters_are_causal(self):
        model=DCRC().eval()
        x=torch.randn(2,11,96);changed=x.clone();changed[:,:,40:]+=10
        with torch.no_grad():
            first=model.encoder(x);second=model.encoder(changed)
        torch.testing.assert_close(first[:,:,:40],second[:,:,:40],rtol=0,atol=0)

    def test_current_target_does_not_enter_current_gate(self):
        rng=np.random.default_rng(42);truth=rng.normal(size=(20,6))
        base=rng.normal(size=(20,6));residual=rng.normal(size=(20,6))
        changed=truth.copy();changed[8:]+=100
        config=dict(beta=12,decay=.9,error_power=2,prior_mix=0)
        a=gate_state_features(truth,base,residual,config)
        b=gate_state_features(changed,base,residual,config)
        np.testing.assert_array_equal(a[0][:9],b[0][:9])
        np.testing.assert_array_equal(a[1][:9],b[1][:9])
        self.assertFalse(np.array_equal(a[0][9:],b[0][9:]))

    def test_latent_mean_is_deterministic_and_gate_is_bounded(self):
        model=VCMG().eval();x=torch.randn(4,123);c=torch.randn(4,4)
        a=torch.randn(4,6,5);l=torch.randn(4,6)
        with torch.no_grad():first=model(x,c,a,l,False);second=model(x,c,a,l,False)
        torch.testing.assert_close(first[0],second[0],rtol=0,atol=0)
        self.assertTrue(bool(((first[0]>0)&(first[0]<1)).all()))
        self.assertTrue(bool((abs(first[1])<=2).all()))

    def test_both_neural_modules_support_training(self):
        model=DCRC();pred,_,_=model(torch.randn(3,96,11));pred.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        model=VCMG()
        inputs=[torch.randn(*s) for s in [(3,123),(3,4),(3,6,5),(3,6),(3,6),(3,6),(3,6)]]
        loss,_=model.objective(*inputs);loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_randomized_backbone_fit_predict(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(50,10)).astype('float32')
        y=rng.normal(size=(50,6)).astype('float32')
        model=PRREDRVFL(10,6,n_layers=3,hidden_dim=12,n_prototypes=3,seed=42).fit(x,y)
        prediction=model.predict(x[:5])
        self.assertEqual(prediction.shape,(5,6));self.assertTrue(np.isfinite(prediction).all())

if __name__=='__main__':unittest.main()
