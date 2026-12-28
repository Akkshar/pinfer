import sys,os
from tokenizers import Tokenizer
w=os.path.expanduser("~/pi-infer-work")
import glob
tj=[p for p in glob.glob(w+"/hf/**/tokenizer.json",recursive=True) if "1.7" in p][0]
t=Tokenizer.from_file(tj);txt=open(w+"/data/wikitext-2-raw/wiki.test.raw",encoding="utf-8",newline="").read()
ids=t.encode(txt,add_special_tokens=False).ids;print(tj,len(ids))
want=[100,200,300,329,363,514,578,579]
parts=[ids[c*512:(c+1)*512] for c in want]
s="".join(t.decode(p,skip_special_tokens=False) for p in parts)
o=w+"/data/m8-outliers.txt";open(o,"w",encoding="utf-8",newline="").write(s)
b=t.encode(s,add_special_tokens=False).ids
print(len(b),b==sum(parts,[]), "\ufffd" in s)
print(repr(t.decode(parts[-1])[:300]))
