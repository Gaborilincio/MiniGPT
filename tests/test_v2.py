import json
import tempfile
import unittest
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from src.model import MiniGPT
from src.model_factory import build_model, count_parameters
from src.prepare_pretraining_data import stable_bucket
from src.sft_dataset import SFTDataset


class V2Tests(unittest.TestCase):
    def test_new_model_parameter_count_and_causal_invariance(self):
        model = build_model({"vocab_size": 64, "contexto": 16, "dimension": 32, "capas": 2, "cabezas": 4, "dropout": 0.0})
        self.assertGreater(count_parameters(model), 0)
        model.eval()
        prefix = torch.tensor([[1, 2, 3]])
        extended = torch.tensor([[1, 2, 3, 4]])
        with torch.inference_mode():
            first = model(prefix)[0]
            second = model(extended)[0][:, :3]
        torch.testing.assert_close(first, second)

    def test_legacy_checkpoint_loads_with_legacy_configuration(self):
        path = Path("checkpoints/best_20k.pt")
        if not path.exists():
            self.skipTest("checkpoint legado no disponible")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = MiniGPT(vocab_size=checkpoint["vocab_size"], contexto=checkpoint["contexto"])
        model.load_state_dict(checkpoint["modelo"])

    def test_sft_labels_only_assistant_content_and_eot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
            tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
            tokenizer.train_from_iterator(["hola respuesta <|system|> <|user|> <|assistant|> <|eot|>"], trainers.BpeTrainer(vocab_size=64, special_tokens=["<|unk|>", "<|eot|>", "<|system|>", "<|user|>", "<|assistant|>"]))
            tokenizer.save(str(root / "tokenizer.json"))
            (root / "data.jsonl").write_text(json.dumps({"messages": [{"role": "system", "content": "sistema"}, {"role": "user", "content": "pregunta"}, {"role": "assistant", "content": "respuesta"}]}) + "\n", encoding="utf-8")
            inputs, labels = SFTDataset(root / "data.jsonl", root / "tokenizer.json", 32)[0]
            self.assertTrue((labels != -100).any())
            self.assertGreaterEqual(int((labels != -100).sum()), 2)

    def test_split_bucket_is_deterministic(self):
        self.assertEqual(stable_bucket("texto estable"), stable_bucket("texto estable"))


if __name__ == "__main__":
    unittest.main()
