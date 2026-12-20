"""Checkpoint inference with causal replay of matured forecast errors."""
from pathlib import Path
import json
import pickle
import numpy as np
import torch
from data_io import load_dataset, flatten_y, denormalize_target
from .features import make_tuned_features, apply_standardizer
from .context import compact_history
from .models import DCRC, VCMG

REGIONS = ("TEN", "CENT", "SE")

def standardizer(x):
    mean = x.mean(0).astype("float32")
    std = x.std(0).astype("float32")
    return mean, np.where(std < 1e-6, 1., std).astype("float32")

def standardize(x, mean, std):
    return np.clip((x-mean)/std, -8, 8).astype("float32")

def gate_state_features(truth, base, residual, config, state=None):
    """Build each row before observing its target, then update the matured state."""
    eb, ec = (np.ones(6), np.ones(6)) if state is None else (state[0].copy(), state[1].copy())
    auxiliary, logits, weights = [], [], []
    for y, b, r in zip(truth, base, residual):
        logit = np.clip(config["beta"] * (eb-ec), -40, 40)
        gamma = 1/(1+np.exp(-logit))
        auxiliary.append(np.stack([eb, ec, eb-ec, np.abs(r), gamma], -1))
        logits.append(logit)
        weights.append(gamma)
        decay, power = config["decay"], config["error_power"]
        eb = decay*eb + (1-decay)*np.abs(y-b)**power
        ec = decay*ec + (1-decay)*np.abs(y-b-r)**power
        mix = np.clip(config.get("prior_mix", 0.), 0, .5)
        eb = (1-mix)*eb + mix
        ec = (1-mix)*ec + mix
    return (np.asarray(auxiliary, dtype="float32"), np.asarray(logits, dtype="float32"),
            np.asarray(weights, dtype="float32"), (eb, ec))

def predict_residual(model, x, device, batch_size=256):
    model.eval()
    outputs = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            output = model(torch.as_tensor(x[i:i+batch_size], dtype=torch.float32, device=device))[0]
            outputs.append(output.cpu().numpy())
    return np.concatenate(outputs).astype("float32")

class PRXVC:
    def __init__(self, root, region, device="auto", checkpoint_dir=None):
        self.root = Path(root)
        self.region = region
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
        self.config = json.loads((self.root/"configs"/f"{region}.json").read_text())
        self.dataset = load_dataset(self.root/"data"/region)
        if self.dataset.metadata["windowing"]["S_stride"] < 6:
            raise ValueError("The evaluation replay requires nonoverlapping six-hour windows.")
        directory = Path(checkpoint_dir)/region if checkpoint_dir else self.root/"checkpoints"/region
        with (directory/"backbone.pkl").open("rb") as stream:
            self.backbone = pickle.load(stream)
        self.feature_mean = np.load(directory/"feature_mean.npy")
        self.feature_std = np.load(directory/"feature_std.npy")
        self.scalers = dict(np.load(directory/"context_scalers.npz"))
        self.dcrc = DCRC().to(self.device)
        self.dcrc.load_state_dict(torch.load(directory/"dcrc.pt", map_location=self.device, weights_only=True))
        self.vcmg = VCMG().to(self.device)
        self.vcmg.load_state_dict(torch.load(directory/"vcmg.pt", map_location=self.device, weights_only=True))
        self.dcrc.eval().requires_grad_(False)
        self.vcmg.eval().requires_grad_(False)

    def backbone_forecast(self, x):
        features = make_tuned_features(self.dataset, x, self.config["feature_params"])
        features = apply_standardizer(features, self.feature_mean, self.feature_std)
        return self.backbone.predict(features).astype("float32")

    def evaluate_split(self, split, state=None, truth_override=None):
        ds = self.dataset
        x = getattr(ds, "X_"+split)
        truth = flatten_y(getattr(ds, "Y_"+split)) if truth_override is None else np.asarray(truth_override, dtype="float32")
        base = self.backbone_forecast(x)
        # The physical-scale test backbone is normalized for the correction path.
        if split == "test":
            base = (denormalize_target(ds, base)-ds.target_mean)/ds.target_std
        residual = predict_residual(self.dcrc, x, self.device) * self.config["gate_params"]["candidate_scale"]
        aux, logit, original_gate, final_state = gate_state_features(truth, base, residual, self.config["gate_params"], state)
        context = compact_history(ds, x)
        physical = standardize(context[:, :123], self.scalers["history_mean"], self.scalers["history_std"])
        calendar = context[:, -4:]
        normalized_aux = standardize(aux, self.scalers["aux_mean"], self.scalers["aux_std"])
        inputs = [torch.as_tensor(v, dtype=torch.float32, device=self.device) for v in (physical, calendar, normalized_aux, logit)]
        with torch.no_grad():
            gamma = self.vcmg(*inputs, sample=False)[0].cpu().numpy()
        prediction = denormalize_target(ds, base+gamma*residual)
        dcrc_prediction = denormalize_target(ds, base+original_gate*residual)
        return {"device": str(self.device), "truth": denormalize_target(ds, truth), "prediction": prediction,
                "dcrc_prediction": dcrc_prediction, "base_normalized": base,
                "residual": residual, "gamma": gamma, "state": final_state,
                "auxiliary": aux, "logit": logit}

    def predict_test(self):
        validation = self.evaluate_split("val")
        test = self.evaluate_split("test", state=validation["state"])
        return validation, test
