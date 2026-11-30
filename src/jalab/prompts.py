"""Fixed train-only demonstrations for the untrained-model baseline."""
from .simplify import build_prompt


def build_fewshot_prompt(source, examples):
    demonstrations = '\n\n'.join(
        f"例{i}\n原文:\n{row['source']}\n書き換え:\n{row['reference']}"
        for i, row in enumerate(examples, 1)
    )
    return demonstrations + '\n\n' + build_prompt({'source': source}, 'plain')
