import json
import tempfile
import unittest
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from src.model import MiniGPT
from src.model_factory import build_model, count_parameters
from src.prepare_pretraining_data import stable_bucket
from src.prepare_pretraining_next import rejection_reason
from src.audit_clean_pretraining_next import classify
from src.prepare_wikipedia_es_stream import clean_wikitext, stable_split
from src.prepare_diverse_sft import signature
from src.pretrain import scheduled_learning_rate
from src.chat import assistant_prompt
from src.convert_pretrain_checkpoint import convert
from src.prepare_oasst1_es import build_path
from src.tokenize_corpus import tokenize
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
            response_ids = tokenizer.encode("respuesta", add_special_tokens=False).ids
            active_labels = labels[labels != -100].tolist()
            self.assertEqual(active_labels[0], response_ids[0])
            self.assertEqual(active_labels[-1], tokenizer.token_to_id("<|eot|>"))

    def test_split_bucket_is_deterministic(self):
        self.assertEqual(stable_bucket("texto estable"), stable_bucket("texto estable"))

    def test_tied_embeddings_are_counted_twice_only_in_state_dict(self):
        model = build_model({"vocab_size": 64, "contexto": 16, "dimension": 32, "capas": 2, "cabezas": 4, "dropout": 0.0})
        self.assertIs(model.token_embedding.weight, model.salida.weight)
        state = model.state_dict()
        self.assertEqual(state["token_embedding.weight"].data_ptr(), state["salida.weight"].data_ptr())
        self.assertGreater(sum(t.numel() for t in state.values()), count_parameters(model))

    def test_new_filter_rejects_web_boilerplate_and_broken_lists(self):
        self.assertEqual(rejection_reason("cookie privacidad javascript " + "palabra " * 50), "boilerplate")
        self.assertEqual(rejection_reason("\n".join(f"- elemento {i}" for i in range(50))), "broken_list")

    def test_relative_learning_rate_warms_and_decays(self):
        config = {"learning_rate": 1e-4, "warmup_steps": 2, "decay_steps": 10, "min_lr_ratio": 0.1}
        self.assertLess(scheduled_learning_rate(config, 1), scheduled_learning_rate(config, 2))
        self.assertGreater(scheduled_learning_rate(config, 2), scheduled_learning_rate(config, 10))
        self.assertEqual(scheduled_learning_rate(config, 20), 1e-5)

    def test_clean_audit_keeps_informative_article_with_product_mention(self):
        text = "Según un estudio, el precio del producto bajó este año. La investigación analiza sus causas, sus efectos sociales y la evolución del mercado durante una década."
        self.assertNotIn("pure_commercial_page", {item["rule"] for item in classify({"text": text, "url": "https://example.org/articulo"})})

    def test_clean_audit_rejects_explicit_product_landing_page(self):
        text = "Comprar producto con descuento. Precio 20 euros. Añadir al carrito. Envío gratis y oferta limitada."
        self.assertIn("pure_commercial_page", {item["rule"] for item in classify({"text": text, "url": "https://example.org/productos/item"})})

    def test_wikipedia_stream_cleaner_removes_markup_but_keeps_article_text(self):
        cleaned = clean_wikitext("{{Ficha|dato=1}} '''Título''' [[Enlace|visible]] <ref>fuente</ref> Texto útil.")
        self.assertEqual(cleaned, "Título visible Texto útil.")
        self.assertEqual(stable_split("00000000", 20), "val")
        self.assertEqual(stable_split("ffffffff", 20), "train")

    def test_converter_rejects_unlisted_checkpoint(self):
        with self.assertRaises(ValueError):
            convert(Path("checkpoints/desconocido.pt"), Path("outputs/x.pt"))

    def test_tokenize_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "train.bin"
            output.write_bytes(b"x")
            with self.assertRaises(FileExistsError):
                tokenize(Path(directory) / "in.jsonl", output, Path("tokenizer/tokenizer_v2.json"))

    def test_diverse_sft_signature_groups_number_only_template_variants(self):
        first = {"messages": [{"role": "assistant", "content": "Plan de 4 pasos: prepara, revisa y comparte."}]}
        second = {"messages": [{"role": "assistant", "content": "Plan de 5 pasos: prepara, revisa y comparte."}]}
        self.assertEqual(signature(first), signature(second))

    def test_sft_drops_window_without_user_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
            tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
            tokenizer.train_from_iterator(["hola respuesta <|system|> <|user|> <|assistant|> <|eot|>"], trainers.BpeTrainer(vocab_size=64, special_tokens=["<|unk|>", "<|eot|>", "<|system|>", "<|user|>", "<|assistant|>"]))
            tokenizer.save(str(root / "tokenizer.json"))
            long_answer = " ".join(["palabra"] * 200)
            (root / "data.jsonl").write_text(json.dumps({"messages": [{"role": "user", "content": "pregunta"}, {"role": "assistant", "content": long_answer}]}) + "\n", encoding="utf-8")
            self.assertEqual(len(SFTDataset(root / "data.jsonl", root / "tokenizer.json", 16)), 0)

    def test_oasst1_builds_alternating_spanish_thread(self):
        base = {"lang": "es", "deleted": False, "review_result": True, "synthetic": False}
        by_id = {
            "a": {**base, "message_id": "a", "parent_id": None, "role": "prompter", "text": "Hola"},
            "b": {**base, "message_id": "b", "parent_id": "a", "role": "assistant", "text": "Hola, ¿qué tal?"},
            "c": {**base, "message_id": "c", "parent_id": "b", "role": "prompter", "text": "Bien"},
            "d": {**base, "message_id": "d", "parent_id": "c", "role": "assistant", "text": "Me alegro"},
        }
        self.assertEqual([m["role"] for m in build_path("d", by_id)], ["user", "assistant", "user", "assistant"])
        by_id["c"]["lang"] = "en"
        self.assertIsNone(build_path("d", by_id))

    def test_generation_prompt_ends_open_at_assistant_marker(self):
        prompt = assistant_prompt([{"role": "user", "content": "Hola"}])
        self.assertTrue(prompt.endswith("<|assistant|>\n"))
        self.assertNotIn("<|eot|>", prompt)
        history = assistant_prompt([{"role": "user", "content": "Hola"}, {"role": "assistant", "content": "Hola."}])
        self.assertIn("<|eot|>\n", history)
        self.assertTrue(history.endswith("<|assistant|>\n"))


if __name__ == "__main__":
    unittest.main()
