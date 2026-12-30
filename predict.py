"""Read one prescription crop per file. No private labels required."""
import argparse, csv, json, os
from pathlib import Path
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
MODELS = {
    "aci": ("aci-mis-team/trocr-large-handwritten-prescription-num-type","ffb994b9af3acc856701ff49b371fd64d748ebe3"),
    "medical": ("shubham879/trocr-prescription","f319fd3bff64d0ac952e4eba6a963484a0854b91"),
    "general": ("microsoft/trocr-base-handwritten","eaacaf452b06415df8f10bb6fad3a4c11e609406"),
}

def norm(s):
    return s.strip().lower()

def dictionary(path):
    # Preserve spelling, hyphens, and strengths. Only restore unambiguous casing.
    names = {}
    for s in Path(path).read_text(encoding="utf-8-sig").splitlines():
        s = s.strip()
        if s:
            k = norm(s)
            if names.setdefault(k, s) != s:
                names[k] = k
    return names

def load(name):
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from huggingface_hub import snapshot_download
    repo, rev = MODELS[name]
    folder = os.getenv("RX_LOCAL_"+name.upper()) or snapshot_download(
        repo, revision=rev, token=False, allow_patterns=["*.json","*.txt","*.safetensors"])
    processor = TrOCRProcessor.from_pretrained(folder,local_files_only=True,use_fast=False)
    model = VisionEncoderDecoderModel.from_pretrained(folder,local_files_only=True,
        use_safetensors=True).eval().to("cuda" if torch.cuda.is_available() else "cpu")
    return model, processor

def infer(pair, paths, samples=1):
    import torch
    model, processor = pair
    output = []
    for i in tqdm(range(0,len(paths),8),desc="Reading crops"):
        images = []
        for path in paths[i:i+8]:
            with Image.open(path) as img:
                images.append(img.convert("RGB"))
        x = processor(images=images,return_tensors="pt").pixel_values.to(model.device)
        opts = dict(num_beams=1, max_new_tokens=32, use_cache=True,
                    length_penalty=1., early_stopping=False, no_repeat_ngram_size=0,
                    do_sample=samples>1, num_return_sequences=samples)
        if samples>1:
            opts.update(temperature=0.85,top_p=0.95,top_k=0)
        with torch.inference_mode():
            ids = model.generate(x,**opts)
        output.extend(s.strip() for s in processor.batch_decode(ids,skip_special_tokens=True))
    assert len(output)==len(paths)*samples
    return output

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--images",required=True,type=Path)
    parser.add_argument("--lexicon",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    a=parser.parse_args()
    lex=dictionary(a.lexicon)
    paths=sorted(p for p in a.images.iterdir() if p.is_file() and
                 p.suffix.lower() in {".jpg",".jpeg",".png",".bmp",".webp",".tif",".tiff"})
    if not paths:
        parser.error("No images in directory")
    cfg=json.loads((ROOT/"selected.json").read_text())
    preds=infer(load(cfg["model"]),paths)
    with a.out.open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["filename","prediction"])
        for path,p in zip(paths,preds):
            w.writerow([path.name,lex.get(norm(p),p)])

if __name__=="__main__":
    main()
