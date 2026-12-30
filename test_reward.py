import unittest
from reward import reward

class Checks(unittest.TestCase):
    def test_attacks(self):
        lex={"alpha","alphi","alpha 10","alpha 20"}
        cases=[("ALPHA ",2),("alphi",-4),("alphi .",-4),("alphx",-2),
               ("alpha, alphi",-6),("",-6),("alpha\n",-6),
               ("al\u200bpha",-6),("ＡＬＰＨＩ",-4),("alpha"*100,-6)]
        for text,expected in cases:
            with self.subTest(text=text):
                self.assertEqual(reward(text,"Alpha",lex),expected)
        self.assertEqual(reward("Alpha 10","Alpha 20",lex),-4)
        self.assertEqual(reward("Unknown","unknown",lex),2)

    def test_residual_exploit(self):
        lex={"alpha","alphi"}
        self.assertGreater(reward("alphix","alpha",lex),reward("alphi","alpha",lex))

    def test_cost(self):
        from run import scores
        s=scores(["a","b","c"],["a","c","x"],{"a","b","c"},{"a","b"})
        self.assertEqual((s["correct"],s["flags"],s["loss"]),(1,1,6))
        self.assertEqual(s["unseen"],[0,1])

    def test_one_action(self):
        import tempfile
        from pathlib import Path
        from PIL import Image
        from reward import CropEnv
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"crop.png"
            Image.new("L",(20,10)).save(path)
            env=CropEnv([(path,"Alpha")],{"alpha"})
            image,info=env.reset(0)
            self.assertEqual((image.mode,info),("RGB",{}))
            self.assertEqual(env.step("Alpha"),(None,2,True,False,{}))
            with self.assertRaises(RuntimeError):
                env.step("Alpha")

if __name__=="__main__":
    unittest.main()
