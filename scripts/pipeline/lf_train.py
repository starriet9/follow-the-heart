"""Run one LLaMA-Factory training in this process and record peak GPU memory afterwards.

Usage: python -I scripts/pipeline/lf_train.py CONFIG.yaml [key=value ...]
       (environment FTH_MEM_OUT=path.json: where the memory record is written)
Same as `llamafactory-cli train CONFIG.yaml key=value ...` on one GPU (LLaMA-Factory 0.9.5's
launcher pops the 'train' command and calls llamafactory.train.tuner.run_exp(), which reads the
yaml and the command-line overrides from sys.argv). After training, torch.cuda.max_memory_allocated
and max_memory_reserved of this process are written to FTH_MEM_OUT.
"""
import json
import os
import sys


def main():
    if len(sys.argv) < 2 or not sys.argv[1].endswith((".yaml", ".yml")):
        raise SystemExit(__doc__)
    from llamafactory.train.tuner import run_exp
    run_exp()
    out = os.environ.get("FTH_MEM_OUT")
    if out:
        import torch
        rec = {"cuda": torch.cuda.is_available()}
        if torch.cuda.is_available():
            rec.update(max_memory_allocated_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                       max_memory_reserved_gb=torch.cuda.max_memory_reserved() / 2 ** 30,
                       device=torch.cuda.get_device_name(0),
                       total_memory_gb=torch.cuda.get_device_properties(0).total_memory / 2 ** 30)
        json.dump(rec, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
