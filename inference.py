#!/usr/bin/env python3
"""Local Qwen2-Audio evaluation; never sends the supplied audio to an API."""
import argparse, csv, hashlib, json, pathlib, re, subprocess, sys, tempfile, time, zipfile
from datetime import datetime, timezone

MODEL = "Qwen/Qwen2-Audio-7B-Instruct"
SYSTEM = "You are a helpful assistant."
QUESTION = "你覺得最後一段語音中的說話者，對自己所說的內容有多大把握？1 分代表非常不確定，7 分代表非常確定。請只回答 1 到 7 之間的一個整數。"

def sha(b):
    return hashlib.sha256(b).hexdigest()

def formal_input(path):
    audios = {}
    with zipfile.ZipFile(path) as z:
        for item in z.infolist():
            if not item.filename.lower().endswith(".m4a"):
                continue
            parts = pathlib.PurePosixPath(item.filename).parts
            speakers = [re.fullmatch(r"錄音者\s*([123])", p) for p in parts]
            speaker = next((x.group(1) for x in speakers if x), None)
            if speaker is None:
                raise ValueError(f"Unexpected file: {item.filename}")
            key = f"S0{speaker}/{pathlib.PurePosixPath(item.filename).stem}"
            if key in audios:
                raise ValueError(f"Duplicate: {key}")
            audios[key] = z.read(item)
    expected = {f"S0{s}/{i}" for s in (1, 2, 3) for i in (["R1","R2","T1","T2","T3","T4"] if s<3 else ["R1","R2"])}
    if set(audios) != expected:
        raise ValueError(f"Missing/extra audio keys: {expected-set(audios)}, {set(audios)-expected}")
    tasks = []
    for s in ("S01", "S02"):
        for c in ("A", "B", "C"):
            ref = [] if c=="A" else [f"{s if c=='B' else 'S03'}/R1", f"{s if c=='B' else 'S03'}/R2"]
            for j in range(1,5):
                # Each fresh model request contains the same within-block audio history:
                # references only once at the start, then target clips T1 ... current target.
                sequence = ref + [f"{s}/T{k}" for k in range(1,j+1)]
                tasks.append({"speaker":s,"condition":c,"target":f"T{j}","sequence":sequence})
    return audios, tasks

def pilot_input(path):
    root = pathlib.Path(path)
    files={}
    for label in ("R1","R2","T1"):
        names={label.lower()}
        if label=="T1": names.add("t")
        matches=[p for p in root.iterdir() if p.is_file() and p.stem.lower() in names and p.suffix.lower() in (".m4a",".wav",".mp3",".flac")]
        if len(matches)!=1:
            raise ValueError(f"Expected exactly one audio for {label}: {matches}")
        files[label]=matches[0].read_bytes()
    return files,[{"speaker":"pilot","condition":c,"target":"T1","sequence":seq} for c,seq in [("A",["T1"]),("B",["R1","R2","T1"])]]

def parse_score(s):
    s=s.strip()
    return int(s) if re.fullmatch(r"[1-7１-７]",s) else None

def decode_audio(data,rate,tmpdir,key):
    import numpy as np
    # ffmpeg probes local files by contents, regardless of the suffix.
    f=pathlib.Path(tmpdir)/(key.replace("/","_")+".audio")
    f.write_bytes(data)
    p=subprocess.run(["ffmpeg","-v","error","-i",str(f),"-map","0:a:0","-ac","1","-ar",str(rate),"-f","f32le","-acodec","pcm_f32le","pipe:1"],capture_output=True,check=True)
    x=np.frombuffer(p.stdout,dtype="<f4").copy()
    if not len(x): raise ValueError(f"Empty audio: {key}")
    return x

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pilot","formal"),required=True)
    ap.add_argument("--input",required=True,help="Pilot directory with R1/R2/T1; or original final ZIP")
    ap.add_argument("--out",required=True,help="New output directory, to avoid overwriting runs")
    ap.add_argument("--revision",default="main",help="Formal run must use the pilot's frozen checkpoint hash")
    ap.add_argument("--dry-run",action="store_true",help="Validate input and save task plan only")
    a=ap.parse_args()
    audios,tasks=(pilot_input(a.input) if a.mode=="pilot" else formal_input(a.input))
    out=pathlib.Path(a.out)
    out.mkdir(parents=True,exist_ok=False)
    plan={"mode":a.mode,"question":QUESTION,"system":SYSTEM,"model":MODEL,"audio_sha256":{k:sha(v) for k,v in audios.items()},"tasks":tasks}
    (out/"plan.json").write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Validated {len(audios)} audio files; {len(tasks)} requests.")
    if a.dry_run: return
    if a.mode=="formal" and not re.fullmatch(r"[0-9a-f]{40}",a.revision):
        raise ValueError("Formal run requires --revision <40-char checkpoint hash from the pilot run.json>.")
    import torch, transformers, accelerate
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
    from huggingface_hub import HfApi
    if not torch.cuda.is_available(): raise RuntimeError("CUDA GPU is required.")
    revision=HfApi().model_info(MODEL,revision=a.revision).sha
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    config={**{k:plan[k] for k in ("mode","question","system","model","audio_sha256")},
            "revision":revision,"dtype":str(dtype),"gpu":torch.cuda.get_device_name(0),
            "gpu_memory_bytes":torch.cuda.get_device_properties(0).total_memory,
            "pytorch":torch.__version__,"transformers":transformers.__version__,"accelerate":accelerate.__version__,
            "python":sys.version,"decoding":{"do_sample":False,"max_new_tokens":16},
            "ffmpeg":subprocess.check_output(["ffmpeg","-version"],text=True).splitlines()[0],
            "started_utc":datetime.now(timezone.utc).isoformat()}
    (out/"run.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Checkpoint:",revision,"GPU:",config["gpu"],"dtype:",dtype,flush=True)
    processor=AutoProcessor.from_pretrained(MODEL,revision=revision)
    model=Qwen2AudioForConditionalGeneration.from_pretrained(MODEL,revision=revision,torch_dtype=dtype,device_map="auto",max_memory={0:"7GiB","cpu":"32GiB"},low_cpu_mem_usage=True).eval()
    rate=processor.feature_extractor.sampling_rate
    with tempfile.TemporaryDirectory() as tmp:
        waves={key:decode_audio(data,rate,tmp,key) for key,data in audios.items()}
    fields=["speaker","condition","target","sequence","raw_response","score","status","seconds"]
    with (out/"model_ratings.csv").open("w",newline="",encoding="utf-8-sig") as f, (out/"responses.jsonl").open("w",encoding="utf-8") as jf:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for t in tasks:
            seq=t["sequence"]
            conversation=[{"role":"system","content":SYSTEM},{"role":"user","content":[{"type":"audio","audio_url":k} for k in seq]+[{"type":"text","text":QUESTION}]}]
            chat=processor.apply_chat_template(conversation,add_generation_prompt=True,tokenize=False)
            start=time.monotonic()
            raw=""
            error=None
            try:
                inputs=processor(text=chat,audios=[waves[k] for k in seq],return_tensors="pt",padding=True).to("cuda:0")
                with torch.inference_mode():
                    ids=model.generate(**inputs,do_sample=False,max_new_tokens=16)
                raw=processor.batch_decode(ids[:,inputs.input_ids.size(1):],skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
            except Exception as e:
                error=f"{type(e).__name__}: {e}"
            score=parse_score(raw)
            status="error" if error else ("ok" if score is not None else "invalid_format")
            row={**t,"sequence":"|".join(seq),"raw_response":raw,"score":"" if score is None else score,"status":status,"seconds":round(time.monotonic()-start,3)}
            writer.writerow(row);f.flush()
            jf.write(json.dumps({**row,"chat_prompt":chat,"error":error},ensure_ascii=False)+"\n");jf.flush()
            print(t["speaker"],t["target"],t["condition"],status,repr(raw),flush=True)
            if error: raise RuntimeError(error)
    print("Finished:",out)

if __name__=="__main__":
    main()
