import json
import unittest

from src.paperlab.p04_fehle import (
    parse_rest16, split_training, sample_training, prompt, target_json,
    decode_prediction, evaluate_sets, CATEGORIES,
)


class P04Tests(unittest.TestCase):
    def test_parse_multi_aspect_and_implicit(self):
        sample = b'''<Reviews><Review rid="r"><sentences><sentence id="1"><text>Great sushi, bad service.</text>
          <Opinions><Opinion target="sushi" category="FOOD#QUALITY" polarity="positive"/>
          <Opinion target="NULL" category="SERVICE#GENERAL" polarity="negative"/></Opinions>
          </sentence></sentences></Review></Reviews>'''
        data = parse_rest16(sample)
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["labels"], ["FOOD#QUALITY|positive", "SERVICE#GENERAL|negative"])

    def test_no_annotation(self):
        rows = parse_rest16(b'<Reviews><sentence id="2"><text>Okay.</text></sentence></Reviews>')
        self.assertEqual(rows[0]["labels"], [])

    def test_overlap_test_remove_train_only(self):
        train = [{"text": t, "labels": [], "id": str(i)} for i, t in enumerate(["Hi", "hi ", "A", "B", "C", "D", "E", "F", "G", "H"])]
        test = [{"text": " HI", "labels": [], "id": "test"}]
        tr, va, meta = split_training(train, test, seed=42, fraction=.25)
        self.assertEqual(meta["excluded_train_records_overlapping_original_test"], 2)
        self.assertNotIn("hi", [r["text"].lower().strip() for r in tr + va])
        self.assertEqual(len(tr) + len(va), 8)

    def test_sampling_reproducible(self):
        rows = [{"text": f"sentence{i}", "labels": []} for i in range(20)]
        self.assertEqual(sample_training(rows, 5, 42), sample_training(rows, 5, 42))
        self.assertEqual(len(sample_training(rows, 5, 42)), 5)

    def test_prompt_and_target(self):
        row = {"labels": ["FOOD#QUALITY|positive", "SERVICE#GENERAL|negative"]}
        self.assertEqual(json.loads(target_json(row, "acsa")), row["labels"])
        self.assertEqual(json.loads(target_json(row, "acd")), ["FOOD#QUALITY", "SERVICE#GENERAL"])
        self.assertIn("### Output", prompt("Good meal", "acsa"))

    def test_parser_strict(self):
        self.assertEqual(decode_prediction('["FOOD#QUALITY|positive"]'), (["FOOD#QUALITY|positive"], True))
        self.assertEqual(decode_prediction("The answer is good"), ([], False))
        self.assertEqual(decode_prediction('["INVENTED|positive"]'), ([], False))
        self.assertEqual(decode_prediction('["FOOD#QUALITY"]', "acd"), (["FOOD#QUALITY"], True))

    def test_metrics(self):
        a = [["a", "b"], ["a"]]
        b = [["a", "c"], []]
        m = evaluate_sets(a, b)
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (1, 1, 2))
        self.assertAlmostEqual(m["micro_f1"], .4)

    def test_loss_mask_and_collator(self):
        from scripts.p04_run import SupervisedDataset, collate_fn
        class FakeTokenizer:
            eos_token = "!"
            pad_token_id = 0
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
                return "S:" + messages[-1]["content"]
            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": [ord(ch) % 100 + 1 for ch in text]}
        tok = FakeTokenizer()
        rows = [{"text": "Nice sushi", "labels": ["FOOD#QUALITY|positive"]},
                {"text": "Bad staff", "labels": ["SERVICE#GENERAL|negative"]}]
        ds = SupervisedDataset(tok, rows, max_length=4000, task="acsa")
        self.assertEqual(len(ds), 2)
        self.assertIn(-100, ds[0]["labels"])
        self.assertTrue(any(x != -100 for x in ds[0]["labels"]))
        batch = collate_fn([ds[0], ds[1]], tok.pad_token_id)
        self.assertEqual(batch["input_ids"].shape, batch["labels"].shape)
        self.assertEqual(batch["input_ids"].shape, batch["attention_mask"].shape)
        self.assertEqual(int((batch["labels"] == -100).sum()), sum(x == -100 for d in ds.items for x in d["labels"]) + sum(max(map(lambda x: len(x["input_ids"]), ds.items)) - len(d["labels"]) for d in ds.items))

    def test_categories(self):
        self.assertEqual(len(CATEGORIES), 12)


if __name__ == "__main__":
    unittest.main()
