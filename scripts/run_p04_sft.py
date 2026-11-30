"""Full-data SFT and dev generation for seed 42 on the fixed data split."""
import json
import subprocess
import sys
from pathlib import Path


def main():
    for seed in (42,):
        run = Path(f'runs/p04/formal/sft-s{seed}')
        result_path = run/'adapter/training_result.json'
        if not result_path.exists():
            print(f'START full-data SFT seed={seed}',flush=True)
            subprocess.run([sys.executable,'-m','jalab.cli','train',f'configs/p04-sft-s{seed}.json'],check=True)
        result = json.loads(result_path.read_text(encoding='utf-8'))
        print(f"SELECT seed={seed} epoch={result['best_epoch']} dev_loss={result['best_dev_loss']}",flush=True)
        subprocess.run([sys.executable,'scripts/p04_predict.py','--input','data/processed/p04/segments/valid.jsonl',
                        '--output',str(run/'valid.jsonl'),'--adapter',result['best_adapter_path'],
                        '--seed',str(seed),'--resume'],check=True)
    print('COMPLETE: seed 42 SFT and development predictions',flush=True)


if __name__ == '__main__':
    main()
