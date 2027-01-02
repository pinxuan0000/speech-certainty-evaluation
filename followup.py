"""Post hoc model checks (Table 5 and Supplement S9).

python followup.py                    # recover Table 5, standard library only
python followup.py --plan             # print all 96 request specifications as JSON
python followup.py --check results.zip  # verify an exported Colab run against S9

The three digits in each entry are individual scores in A/B/C order.
The original server run used the same P0 scores. Each Colab request used
one fresh conversation, sampling disabled, max_new_tokens=16, mono 16 kHz.
T4 with FP16 and CPU offloading, Transformers 4.51.3, PyTorch 2.14.1+cu130,
Accelerate 1.16.0. Use the ordered clip IDs with the processor in inference.py.
The audio and individual listener ratings are not distributed here.
"""
import argparse
import json
import zipfile
from statistics import mean

MODEL = "Qwen/Qwen2-Audio-7B-Instruct"
REVISION = "0a095220c30b7b31434169c3086508ef3ea5bf0a"
SYSTEM = "You are a helpful assistant."
PROMPTS = {
    "P0": "你覺得最後一段語音中的說話者，對自己所說的內容有多大把握？1 分代表非常不確定，7 分代表非常確定。請只回答 1 到 7 之間的一個整數。",
    "P1": "最後一段語音中的說話者，聽起來對自己說的內容有幾分把握？1 分代表非常不確定，7 分代表非常確定。請只回答 1 到 7 之間的一個整數。",
    "P2": "1 分代表非常不確定，7 分代表非常確定。你覺得最後一段語音中的說話者，對自己所說的內容有多大把握？請只回答 1 到 7 之間的一個整數。",
    "ISO": "你覺得最後一段語音中的說話者，對自己所說的內容有多大把握？1 分代表非常不確定，7 分代表非常確定。請只回答 1 到 7 之間的一個整數。"
}
SCORES = {
    "P0": ['555', '555', '555', '577', '555', '555', '555', '555'],
    "P1": ['755', '555', '577', '777', '555', '555', '575', '577'],
    "P2": ['555', '555', '577', '577', '555', '555', '555', '555'],
    "ISO": ['555', '555', '555', '555', '555', '555', '555', '555'],
}


def requests():
    for arm in PROMPTS:
        for s in (1, 2):
            speaker = f"S0{s}"
            for condition, source in zip("ABC", [None, speaker, "S03"]):
                refs = [f"{source}/R1", f"{source}/R2"] if source else []
                for j in range(1, 5):
                    start = j if arm == "ISO" else 1
                    seq = refs + [f"{speaker}/T{k}" for k in range(start, j+1)]
                    yield dict(arm=arm, speaker=speaker, condition=condition,
                               target=f"T{j}", sequence=seq)


def check(path):
    with zipfile.ZipFile(path) as archive:
        config = json.loads(archive.read("config.json"))
        rows = [json.loads(x) for x in archive.read("responses.jsonl").splitlines()]
    for key, value in dict(model=MODEL, revision=REVISION, system=SYSTEM,
                           prompts=PROMPTS, decoding=dict(do_sample=False, max_new_tokens=16)).items():
        if config[key] != value:
            raise ValueError(key)
    for i, (q, r) in enumerate(zip(requests(), rows, strict=True)):
        index = i // 12 % 2 * 4 + i % 4
        score = SCORES[q["arm"]][index]["ABC".index(q["condition"])]
        if (any(q[k] != r[k] for k in q) or r["status"] != "ok"
                or r["raw_response"].strip() != score or int(score) != r["score"]):
            raise ValueError(f"Mismatch at request {i}")
    print("All 96 records match.")


def report():
    print("Setting    A     B     C   B-A   B-C   changed vs P0")
    for arm, cells in SCORES.items():
        a, b, c = [mean(map(int, col)) for col in zip(*cells)]
        changed = [sum(x != y for x, y in zip(row, base))
                   for row, base in zip(cells, SCORES["P0"])]
        n = sum(changed)
        print(f"{arm:6} {a:5.2f} {b:5.2f} {c:5.2f} {b-a:5.2f} {b-c:5.2f}   {n}")
        if arm == "ISO":
            t1 = sum(changed[::4])
            print(f"T1 repeats: {t1}/6 changed. T2-T4: {n-t1}/18 changed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.check:
        check(args.check)
    if args.plan:
        print(json.dumps(dict(model=MODEL, revision=REVISION, system=SYSTEM,
                              prompts=PROMPTS, tasks=list(requests())), ensure_ascii=False))
    else:
        report()
