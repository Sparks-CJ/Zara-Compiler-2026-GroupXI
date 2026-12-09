
import os
import sys
import unittest

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from lexer import ZaraLexer


class TestZaraLexer(unittest.TestCase):

    def setUp(self):
        self.lexer = ZaraLexer()

    def token_pairs(self, source):
        tokens, errors = self.lexer.tokenize(source)
        return [(t.type, t.value) for t in tokens], errors

    def test_data_types(self):
        pairs, errors = self.token_pairs(
            "int float string array stack"
        )
        self.assertEqual(
            pairs,
            [
                ("TYPE", "int"),
                ("TYPE", "float"),
                ("TYPE", "string"),
                ("TYPE", "array"),
                ("TYPE", "stack"),
                ("EOF", ""),
            ],
        )
        self.assertEqual(errors, [])

    def test_keywords_and_identifiers(self):
        pairs, errors = self.token_pairs(
            "if else do while for func return class inherits new of total"
        )
        self.assertEqual(
            pairs,
            [
                ("KEYWORD", "if"),
                ("KEYWORD", "else"),
                ("KEYWORD", "do"),
                ("KEYWORD", "while"),
                ("KEYWORD", "for"),
                ("KEYWORD", "func"),
                ("KEYWORD", "return"),
                ("KEYWORD", "class"),
                ("KEYWORD", "inherits"),
                ("KEYWORD", "new"),
                ("KEYWORD", "of"),
                ("IDENTIFIER", "total"),
                ("EOF", ""),
            ],
        )
        self.assertEqual(errors, [])

    def test_operators(self):
        pairs, errors = self.token_pairs("= == * / - >")
        self.assertEqual(
            pairs,
            [
                ("ASSIGN", "="),
                ("EQ", "=="),
                ("MUL", "*"),
                ("DIV", "/"),
                ("SUB", "-"),
                ("GT", ">"),
                ("EOF", ""),
            ],
        )
        self.assertEqual(errors, [])

    def test_literals(self):
        pairs, errors = self.token_pairs(
            '42 3.14 "hello Zara"'
        )
        self.assertEqual(
            pairs,
            [
                ("INT_LITERAL", "42"),
                ("FLOAT_LITERAL", "3.14"),
                ("STRING_LITERAL", '"hello Zara"'),
                ("EOF", ""),
            ],
        )
        self.assertEqual(errors, [])

    def test_ignores_comments(self):
        pairs, errors = self.token_pairs(
            "int age = 20; // comment\nage"
        )
        self.assertEqual(
            pairs,
            [
                ("TYPE", "int"),
                ("IDENTIFIER", "age"),
                ("ASSIGN", "="),
                ("INT_LITERAL", "20"),
                ("SEMICOLON", ";"),
                ("IDENTIFIER", "age"),
                ("EOF", ""),
            ],
        )
        self.assertEqual(errors, [])

    def test_invalid_character(self):
        _, errors = self.lexer.tokenize("int age = 20 @ 5;")
        self.assertEqual(len(errors), 1)
        self.assertIn(
            "Unexpected character '@'", str(errors[0])
        )
        self.assertEqual(errors[0].line, 1)
        self.assertEqual(errors[0].column, 14)

    def test_unterminated_string(self):
        _, errors = self.lexer.tokenize(
            'string message = "hello'
        )
        self.assertEqual(len(errors), 1)
        self.assertIn(
            "Unterminated string literal", str(errors[0])
        )
        self.assertEqual(errors[0].line, 1)

    def test_line_and_column_tracking(self):
        tokens, errors = self.lexer.tokenize(
            "int first;\n  float second;"
        )
        self.assertEqual(errors, [])

        first = next(t for t in tokens if t.value == "first")
        second = next(t for t in tokens if t.value == "second")

        self.assertEqual((first.line, first.column), (1, 5))
        self.assertEqual((second.line, second.column), (2, 9))


if __name__ == "__main__":
    unittest.main(verbosity=2)
