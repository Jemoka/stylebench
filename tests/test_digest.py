"""Exercise the public digest on committed parent/child snapshots."""
from pathlib import Path
from subprocess import check_output
from tempfile import TemporaryDirectory
import unittest

from stylebench.ast import Hunk, Scope
from stylebench.context.source import file_at
from stylebench.context.packing import pack_digest


class DigestTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        self.git("init","-q")
        self.git("config","user.email","test@example.org")
        self.git("config","user.name","test")
        (self.repo/"ops.h").write_text("int changed_helper(int mode);\n")
        self.body = ('#include "ops.h"\nstatic int target(int mode) {\n'
                     '    if (mode) {\n        return 1;\n    }\n    return 0;\n}\n'
                     'int use(void) { return target(1) + target(2); }\n')
        (self.repo/"ops.c").write_text(self.body)
        self.first = self.commit()
        (self.repo/"ops.c").write_text(self.body.replace("return 1;","return changed_helper(7);"))
        self.second = self.commit()

    def git(self,*args):
        return check_output(["git","-C",self.repo,*args]).decode().strip()

    def commit(self):
        self.git("add",".")
        self.git("commit","-qm","fixture")
        return self.git("rev-parse","HEAD")

    def target(self,revision):
        node, = file_at(self.repo,revision,"ops.c").definitions[b"target"]
        return Hunk(repo=self.repo,revision=revision,path="ops.c",code=node.text.decode(),
                    start_byte=node.start_byte,end_byte=node.end_byte,scope=Scope.FUNCTION)

    def test_entry_edit_and_cross_file_declaration(self):
        h = self.target(self.second)
        (self.repo/"ops.h").write_text("INVALID WORKING TREE")
        local,edit,related = [h.digest(level) for level in range(3)]
        self.assertIn("static int target",local)
        self.assertNotIn("return 1;",local)
        self.assertIn("before edit\n        return 1;",edit)
        self.assertIn("after edit\n        return changed_helper(7);",edit)
        self.assertIn("if (mode)",edit)
        self.assertNotIn("ops.h",edit)
        self.assertIn("ops.h\nint changed_helper(int mode);",related)
        self.assertEqual(related,h.digest(2))
        for level in [-1,3,True]:
            with self.assertRaises(ValueError):
                h.digest(level)

    def test_new_definition_and_statement(self):
        h = self.target(self.first)
        self.assertEqual(h.digest(0),h.digest(2))
        source = file_at(self.repo,self.first,"ops.c").source
        i = source.index(b"return 1;")
        statement = h.model_copy(update=dict(start_byte=i,end_byte=i+9,code="return 1;",scope=Scope.EXPRESSION))
        self.assertEqual(statement.digest(),h.digest())

    def test_changed_parameter_retrieves_distinct_actuals(self):
        (self.repo/"ops.c").write_text(self.body.replace("return 1;","return mode;")
                                      .replace("return target(1) + target(2);","if (target(1)) return 1;\nreturn target(2);"))
        related = self.target(self.commit()).digest(2).split("\x1erelated\n")[1]
        self.assertIn("target(1)",related)
        self.assertIn("target(2)",related)

    def test_budget_preserves_start_end_and_equal_edit_budgets(self):
        class Tokens:
            cls_token_id,sep_token_id = 1,2

            def encode(self,value,**kwargs):
                return list(map(ord,value))

            def convert_tokens_to_ids(self,_):
                return 7

        base = "path\nf.c\x1ebefore edit\n"+"a"*400+"\x1eafter edit\n"+"b"*400
        tail = "\x1efunction\n"+"c"*1500+"z"
        controls = [pack_digest(base+s+tail,Tokens()) for s in ("","\x1erelated\n"+"d"*400)]
        for ids,sections in controls:
            self.assertEqual(len(ids),1024)
            self.assertEqual(ids[-2],ord("z"))
            self.assertEqual(sections["before edit"],(400,220))
            self.assertEqual(sections["after edit"],(400,220))
