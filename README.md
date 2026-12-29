# What makes ternary-weight neural networks tolerate hardware faults?

Code and results for the article "What makes ternary-weight neural
networks tolerate hardware faults? Storage format, perturbation-aware training and
batch-normalization recalibration".

## Contents

- `scripts/`: the complete pipeline, one self-contained Python script per step.
- `results/`: every output of the pipeline, in the folder layout the scripts write.
- `MANIFEST.csv`: every file with its size and SHA-256 checksum.
- `environment.txt`, `requirements.txt` (key packages) and `requirements_full.txt`
  (complete environment).

## Running

Each script has a project folder at the top (`ROOT` or `cfg.root`, set to
`C:/STL_Revision` in our runs). Set it to a folder of your choice and run the scripts in
this order. Each step reads the outputs of the earlier ones and skips runs that already exist.

| Script | Purpose | Results in the article |
| --- | --- | --- |
| `stage0_sanity_timing.py` | Unit tests of gradient flow for every quantizer, including a regression test for a TWN implementation whose latent weights receive no gradient, timing and toolchain checks | Methods |
| `stage1_tuning.py` | Hyperparameter search on the validation splits with seed 0 | Table 1 |
| `stage2_main.py` | Main training, five seeds per configuration, clean evaluation | Table 2, Appendix B |
| `stage2b_rl.py` | PPO policies on LunarLander-v3 and Hopper-v5, ten seeds, fault evaluation | Table 5, Figure 6, Appendix C |
| `stage3_faults.py` | Stuck-at-zero, non-zero, block and bit faults, IEEE-754 and ternary storage, bit-position sweep, recalibration | Figures 1 to 3, Table 3, Appendix A |
| `stage3b_int8_clip.py` | Range-clipped FP32 and INT8 storage of the FP32-weight models | Table 3, Figure 1 |
| `stage4_yield_hardware.py` | Production-lot yield, INT8 activations, Yosys synthesis and formal equivalence checks | Figure 5, Table 6, Section 4.1 |
| `stage5_ablations.py` | STL design ablations, CKA representation similarity, latent-weight statistics | Table 4, Figure 4 |
| `stage6_analysis.py` | Statistics, tables and figures of the main text | all main tables and figures |
| `stage7_appendix.py` | Tables at every fault level, training diagnostics, learning curves | Appendices A to C |

The results were produced on Windows with an NVIDIA GPU; see `environment.txt`.
Synthesis used Yosys through the `yowasp-yosys` package.

## Data

Fashion-MNIST and CIFAR-10 are downloaded through torchvision on first use. Their
validation splits are drawn from the training sets with a fixed seed inside the scripts.

RadioML 2018.01A is available from DeepSig (https://www.deepsig.ai/datasets) as the file
`GOLD_XYZ_OSC.0001_1024.hdf5`. Set `radioml_h5` in the configuration block at the top of
each script that uses it (`stage0` to `stage5`, except `stage2b_rl.py`) to the location of
this file. The scripts split the frames into training, validation and test partitions of
70%, 15% and 15% with a fixed seed, and then draw subsets of 25%, 20% and 50% of these
partitions, stratified by class and signal-to-noise ratio, also with a fixed seed. The data
used in the study are therefore reproduced exactly from the original file.

## Licence

The code is released under the MIT licence (see `LICENSE`). The results and figures may be
reused with citation of the article.
