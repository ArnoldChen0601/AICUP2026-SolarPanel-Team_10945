"""Check that every text-mode open, read_text and write_text in solarpanel/ and scripts/ names its encoding."""
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class EncodingTests(unittest.TestCase):
    NOT_TEXT_FILES = {'Image', 'archive'}  # Image.open and archive.open (ZIP members) open binary files

    def offending_calls(self, path):
        found = []
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if not isinstance(node, ast.Call):
                continue
            function, keywords = node.func, {k.arg for k in node.keywords}
            if isinstance(function, ast.Attribute) and function.attr in ('read_text', 'write_text'):
                if 'encoding' not in keywords:
                    found.append(node.lineno)
            elif (isinstance(function, ast.Name) and function.id == 'open') or \
                    (isinstance(function, ast.Attribute) and function.attr == 'open'):
                if getattr(getattr(function, 'value', None), 'id', None) in self.NOT_TEXT_FILES:
                    continue
                position = 1 if isinstance(function, ast.Name) else 0  # open(path, mode) / path.open(mode)
                mode = node.args[position].value \
                    if len(node.args) > position and isinstance(node.args[position], ast.Constant) else 'r'
                mode = next((k.value.value for k in node.keywords if k.arg == 'mode'), mode)
                if 'b' not in mode and 'encoding' not in keywords:
                    found.append(node.lineno)
        return found

    def test_package_and_scripts_name_the_encoding_of_every_text_file(self):
        files = sorted([*(ROOT / 'solarpanel').rglob('*.py'), *(ROOT / 'scripts').glob('*.py')])
        offenders = {str(p.relative_to(ROOT)): self.offending_calls(p) for p in files}
        self.assertEqual({k: v for k, v in offenders.items() if v}, {})


if __name__ == '__main__':
    unittest.main()
