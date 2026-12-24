import unittest

from src.contextpilot import ToolLibrary


class CharacterTokenizer:
    def encode(self, text, **kwargs):
        return list(text)

    def decode(self, tokens, **kwargs):
        return "".join(tokens)


class LoadDocumentTest(unittest.TestCase):
    def test_middle_truncation_respects_source_token_budget(self):
        tools = ToolLibrary.__new__(ToolLibrary)
        tools.tokenizer = CharacterTokenizer()
        tools.document = "abcdefgh"
        tools._load_document_truncate_side = "middle"
        for budget, prefix, suffix in ((1, "a", ""), (4, "ab", "gh"), (5, "abc", "gh")):
            with self.subTest(budget=budget):
                tools._max_context = budget
                result = tools.loadDocument({})
                marker = f"\n\n[... {8 - budget} tokens truncated from the middle ...]\n\n"
                self.assertEqual(result["document_content"], prefix + marker + suffix)
                self.assertEqual(result["kept_tokens"], len(prefix) + len(suffix))
