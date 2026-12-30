"""A one-step image-to-text environment. No labels in observations."""
import re
import unicodedata
from predict import norm

def reward(text, target, lex):
    if not isinstance(text,str) or len(text)>128:
        return -6.
    if any(unicodedata.category(c).startswith("C") for c in text):
        return -6.
    p,t=norm(text),norm(target)
    if not p or not t:
        return -6.
    if p==t:
        return 2.
    if p in lex:
        return -4.
    clean=norm(unicodedata.normalize("NFKC",p)).strip(" .,!?:;")
    if clean in lex and clean!=t:
        return -4.
    if re.search(r"[,;|/]|\bor\b",p) or len(p)>max(12,2*len(t)):
        return -6.
    # No graded edit bonus. Protect digits and discourage deleting strength.
    if re.findall(r"\d+(?:\.\d+)?",p)!=re.findall(r"\d+(?:\.\d+)?",t):
        return -4.
    return -2.

class CropEnv:
    def __init__(self,rows,lex):
        self.rows=rows
        self.lex=lex
        self.active=False

    def reset(self,i):
        from PIL import Image
        path,self.target=self.rows[i]
        with Image.open(path) as im:
            obs=im.convert("RGB")
        self.active=True
        return obs, {}

    def step(self,text):
        if not self.active:
            raise RuntimeError("reset before each action")
        self.active=False
        return None,reward(text,self.target,self.lex),True,False,{}
