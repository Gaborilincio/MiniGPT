import json
import tempfile
import unittest
from pathlib import Path

from src.prepare_diverse_sft import prepare, signature


class SplitTests(unittest.TestCase):
    def test_families_present_and_templates_disjoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            source.mkdir()
            records = []
            for family in ('plan', 'explanation'):
                for letter in 'abcdefghij':
                    for variant in range(2):
                        records.append({'messages': [
                            {'role': 'user', 'content': f'{family} {letter} {variant}'},
                            {'role': 'assistant', 'content': f'{family} {letter} Una respuesta completa con suficiente texto para verificar la particion.'}],
                            'metadata': {'task_family': family}})
            (source / 'train.jsonl').write_text('\n'.join(map(json.dumps, records)), encoding='utf-8')
            for split in ('validation', 'test'):
                (source / f'{split}.jsonl').write_text('', encoding='utf-8')
            prepare(source, root / 'result')
            groups = []
            for split in ('train', 'validation', 'test'):
                rows = [json.loads(line) for line in (root / 'result' / f'{split}.jsonl').read_text().splitlines()]
                self.assertEqual({r['metadata']['task_family'] for r in rows}, {'plan', 'explanation'})
                groups.append({signature(r) for r in rows})
            for i in range(3):
                for j in range(i):
                    self.assertFalse(groups[i] & groups[j])
