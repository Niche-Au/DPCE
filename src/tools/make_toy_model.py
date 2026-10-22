#!/usr/bin/env python
"""Build a tiny three-element DeePMD model, so "is it only water?" can be answered.

  python tools/make_toy_model.py [workdir]

Every model on this node is water, so the claim "the backend is not water-specific"
has never been tested against a model that is not water.  Reading the source for
hardcoded element names is not a test -- it only shows where someone thought to look.

This trains a deliberately meaningless Cu/Ag/Au model on random frames.  The physics is
garbage and does not matter: what is being tested is whether a model with `ntypes=3`,
a different `sel`, a different `rcut` and a different fitting width goes through
`dp freeze` -> `dp compress` -> the IR frontend -> the CUDA chain, and whether the
chain reproduces the frozen graph on it.  A model that cannot be lowered fails here
just as loudly as one that lowers to the wrong numbers.

Writes <workdir>/{data,input.json} and leaves the dp commands to the caller.
"""
import json
import os
import sys

import numpy as np

TYPE_MAP = ["Cu", "Ag", "Au"]
N_PER_TYPE = 8                       # 24 atoms: enough neighbours to be non-trivial
NTYPES = len(TYPE_MAP)
NFRAMES = 12
RCUT = 5.0
BOX = 12.0


def main():
    wd = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "toy3")
    data = os.path.join(wd, "data", "set.000")
    os.makedirs(data, exist_ok=True)

    # A fixed, evenly spaced lattice so atoms are inside rcut of each other and the
    # descriptor actually sees neighbours -- random points in a box would leave most
    # atoms isolated and the table lookup would only ever hit one segment.
    n = N_PER_TYPE * NTYPES
    side = int(np.ceil(n ** (1.0 / 3.0)))
    grid = np.stack(np.meshgrid(*([np.arange(side)] * 3), indexing="ij"),
                    -1).reshape(-1, 3)[:n].astype(np.float64)
    base = grid * (BOX / side)
    atype = np.repeat(np.arange(NTYPES), N_PER_TYPE).astype(np.int64)

    rng = np.random.default_rng(20260922)
    coords, boxes, energies, forces = [], [], [], []
    for _ in range(NFRAMES):
        pos = base + rng.normal(0.0, 0.15, base.shape)
        coords.append(pos.reshape(-1))
        boxes.append(np.eye(3).reshape(-1) * BOX)
        energies.append(float(rng.normal(0.0, 1.0)))
        forces.append(rng.normal(0.0, 0.1, pos.shape).reshape(-1))

    np.save(os.path.join(data, "coord.npy"), np.array(coords))
    np.save(os.path.join(data, "box.npy"), np.array(boxes))
    np.save(os.path.join(data, "energy.npy"), np.array(energies))
    np.save(os.path.join(data, "force.npy"), np.array(forces))
    with open(os.path.join(wd, "data", "type.raw"), "w") as f:
        f.write("\n".join(str(t) for t in atype) + "\n")
    with open(os.path.join(wd, "data", "type_map.raw"), "w") as f:
        f.write("\n".join(TYPE_MAP) + "\n")

    inp = {
        "model": {
            "type_map": TYPE_MAP,
            "descriptor": {
                "type": "se_e2_a",
                "sel": [16, 16, 16],
                "rcut": RCUT,
                "rcut_smth": 0.5,
                "neuron": [16, 32],
                "resnet_dt": False,
                "axis_neuron": 4,
                "seed": 1,
                "activation_function": "tanh",
                "type_one_side": False,
                "exclude_types": [],
                "precision": "float64",
                "trainable": True,
            },
            "fitting_net": {
                "neuron": [32, 32],
                "resnet_dt": False,
                "seed": 1,
                "type": "ener",
                "activation_function": "tanh",
                "precision": "float64",
                "trainable": True,
            },
        },
        "learning_rate": {"type": "exp", "start_lr": 0.001, "stop_lr": 3.51e-5,
                          "decay_steps": 100},
        "loss": {"type": "ener", "start_pref_e": 1.0, "limit_pref_e": 1.0,
                 "start_pref_f": 1.0, "limit_pref_f": 1.0,
                 "start_pref_v": 0.0, "limit_pref_v": 0.0},
        "training": {
            "training_data": {"systems": ["data"], "batch_size": 4},
            "validation_data": {"systems": ["data"], "batch_size": 4, "numb_btch": 1},
            "numb_steps": 200,
            "disp_file": "lcurve.out",
            "disp_freq": 50,
            "save_freq": 100,
            "save_ckpt": "model.ckpt",
        },
    }
    with open(os.path.join(wd, "input.json"), "w") as f:
        json.dump(inp, f, indent=1)

    print("=== toy model written to %s" % wd)
    print("  type_map %s  natoms %d  sel %s  rcut %s"
          % (TYPE_MAP, n, inp["model"]["descriptor"]["sel"], RCUT))
    print("  data %d frames in %s" % (NFRAMES, data))


if __name__ == "__main__":
    main()
