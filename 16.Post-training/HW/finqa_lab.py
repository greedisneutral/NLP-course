"""Вспомогательные функции к заданию по дообучению Qwen2.5 на FinQA."""


import ast, copy, hashlib, json, math, operator, random, re, sys, time
from collections import Counter
from pathlib import Path
from statistics import mean
from importlib.metadata import version, PackageNotFoundError
import subprocess
try:
    installed = version("transformers")
except PackageNotFoundError:
    installed = None
if installed != "4.57.6":
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6"])

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED, MAX_NEW, N_SFT, SFT_BATCH = 336, 64, 1024, 8
ROUNDS, N_PROMPTS, G, MICRO, INNER = 16, 8, 8, 4, 2
SFT_LR, RL_LR, BETA, EPS_CLIP = 3e-4, 4e-5, 0.04, 0.2
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.float32 if device == "cpu" else torch.bfloat16
if device == "cuda" and torch.cuda.get_device_capability()[0] < 8:
    dtype = torch.float16

def packs(seq, n):
    return [seq[i:i+n] for i in range(0, len(seq), n)]

def table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    display(Markdown("\n".join("| " + " | ".join(map(str,row)) + " |" for row in lines)))

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

print(torch.cuda.get_device_name() if device=="cuda" else device, dtype)
if device=="cpu":
    print("Для обучения в Colab выберите GPU и перезапустите ноутбук.")


MODEL_ID = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, padding_side="left")
tok.pad_token = tok.eos_token
EOS = tok.eos_token_id

TEMPLATE = """Use the report to answer the question. Write only one arithmetic expression with numbers, parentheses and + - * /. Express rates as fractions of one.
Report: Sales were 80, costs were 26 and 9 units were sold.
Question: What was profit per unit?
Formula: (80 - 26) / 9

Report: {facts}
Question: {question}
Formula:"""
def prompt(r):
    return TEMPLATE.format(facts=r["facts"],question=r["question"])

def encode(text):
    return tok.encode(text,add_special_tokens=False)

def make_example(r):
    return dict(q=encode(prompt(r)),a=encode(" "+r["formula"])+[EOS])

ARITH = {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
LITERAL = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?|\.\d+%?")

def calculate(text):
    def normalize(match):
        s = match[0].replace(",","")
        return str(float(s[:-1])/100) if s.endswith("%") else s
    def visit(node):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            return float(node.value)
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            return (-1 if isinstance(node.op,ast.USub) else 1)*visit(node.operand)
        if isinstance(node,ast.BinOp) and type(node.op) in ARITH:
            return ARITH[type(node.op)](visit(node.left),visit(node.right))
        raise ValueError("Недопустимый элемент формулы")
    text = text.strip().replace("−","-").replace("×","*").replace("÷","/")
    if not 1<=len(text)<=256 or not re.fullmatch(r"[0-9.,%+*/() \t-]+",text):
        return None
    # До преобразования процентов исключаем записи вида 1%2.
    if re.search(r"%[0-9.]",text):
        return None
    try:
        cleaned = LITERAL.sub(normalize,text)
        if "," in cleaned or "%" in cleaned:
            return None
        # По дереву выражения вычисляем только те операции, которые определены в visit.
        tree = ast.parse(cleaned,mode="eval").body
        if not 1<=sum(isinstance(n,ast.BinOp) for n in ast.walk(tree))<=7:
            return None
        result = visit(tree)
        return round(result,5) if math.isfinite(result) else None
    except (ValueError,SyntaxError,ArithmeticError,RecursionError):
        return None


from urllib.request import urlopen

DATA_REV = "0f16e2867befa6840783e58be38c9efb9229d742"
def load_split(name, checksum):
    file = Path("hw3_cache") / f"finqa-{DATA_REV[:8]}" / f"{name}.json"
    url = f"https://raw.githubusercontent.com/czyssrs/FinQA/{DATA_REV}/dataset/{name}.json"
    with (file.open("rb") if file.exists() else urlopen(url, timeout=180)) as source:
        raw = source.read()
    assert hashlib.sha256(raw).hexdigest() == checksum, f"Проверьте файл {file}"
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(raw)
    return json.loads(raw)

raw_train = load_split("train", "49f237eb9779b569473b26b08048867d04635a7cc39ad6a7a5664c55bb428db6")
raw_test = load_split("test", "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc")
assert (len(raw_train), len(raw_test)) == (6251, 1147)

# Исключаем совпадения по любому из четырёх признаков со всем исходным тестом.
def keys(row):
    qa = row["qa"]
    question = tuple(re.findall("[0-9a-z]+", qa["question"].lower()))
    return (row["filename"].rsplit("/", 1)[0], str(row["table"]), question, tuple(sorted(qa["gold_inds"].values())))

reserved = [set(values) for values in zip(*map(keys, raw_test))]
symbols = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}

def prepare(rows, allowed_steps, training=False):
    for row in rows:
        qa, steps = row["qa"], len(row["qa"]["steps"])
        ops = re.findall(r"(\w+)\(", qa["program"])
        if steps not in allowed_steps or type(qa["exe_ans"]) not in (int, float) or set(ops) - symbols.keys():
            continue
        # Заменяем ссылки вида #0 выражениями из предыдущих шагов.
        results = []
        def expand(arg):
            arg = arg.strip()
            if arg.startswith("#"):
                return results[int(arg[1:])]
            return "-1" if arg == "const_m1" else arg.removeprefix("const_")
        for op, a, b in re.findall(r"(\w+)\(([^,()]+),\s*([^()]+)\)", qa["program"]):
            results.append(f"({expand(a)} {symbols[op]} {expand(b)})")
        formula = results[-1][1:-1]
        assert len(results) == steps and calculate(formula) == qa["exe_ans"], row["id"]
        fields = keys(row)
        if training and any(v in blocked for v, blocked in zip(fields, reserved)):
            continue
        # Восстанавливаем порядок фрагментов в отчёте — текст, таблица, текст.
        def position(key):
            kind, number = key.split("_")
            i = int(number)
            return (1, i) if kind == "table" else (0 if i < len(row["pre_text"]) else 2, i)
        sources = sorted(qa["gold_inds"], key=position)
        facts = "\n".join(" ".join(qa["gold_inds"][k].split()) for k in sources)
        yield dict(id=row["id"], report=fields[0], question=qa["question"].strip(), facts=facts,
                   target=qa["exe_ans"], steps=steps, formula=formula, program=qa["program"], sources=sources)

evaluation = list(prepare(raw_test, (2, 3)))
train = list(prepare(raw_train, range(1, 7), training=True))
q_len = {r["id"]: len(encode(prompt(r))) for r in train + evaluation}
assert Counter(r["steps"] for r in evaluation) == {2: 407, 3: 55}

# При повторе запроса оставляем первую задачу, отдаём приоритет двум и трём действиям.
rng = random.Random(SEED)
eligible = [r for r in train if r["steps"] in (2, 3)]
unique = {}
for r in rng.sample(eligible, len(eligible)) + train:
    unique.setdefault((r["facts"], r["question"]), r)
batch_rng_state = rng.getstate()
pool = [r for r in unique.values() if r["steps"] in (2, 3)]
other = [r for r in unique.values() if r["steps"] not in (2, 3)]
assert (len(train), len(unique), len(pool)) == (3171, 3138, 1210)
assert not set(map(prompt, unique.values())) & set(map(prompt, evaluation))

# Индексы вопросов в pool. Каждая строка задаёт два последовательных раунда GRPO.
indices = [
    1197, 44, 259, 61, 8, 576, 33, 43,    25, 359, 675, 63, 7, 155, 537, 76,
    282, 319, 591, 337, 27, 72, 37, 62,   278, 38, 41, 59, 1205, 5, 1188, 168,
    205, 237, 306, 632, 50, 74, 73, 51,   415, 70, 482, 45, 6, 446, 18, 2,
    55, 565, 77, 69, 600, 42, 262, 66,    412, 67, 455, 23, 60, 4, 218, 230,
    75, 1180, 30, 139, 15, 510, 194, 79,  78, 657, 47, 638, 40, 49, 1172, 120,
    32, 10, 437, 16, 34, 24, 90, 372,     21, 57, 248, 300, 52, 245, 1, 398,
    29, 100, 11, 13, 637, 206, 56, 28,    242, 14, 461, 53, 256, 26, 12, 615,
    64, 529, 175, 578, 35, 1164, 39, 0,   114, 3, 36, 65, 20, 567, 1192, 546,
]
rl_rows = [pool[i] for i in indices]
rl_ids = {r["id"] for r in rl_rows}
assert len(rl_ids) == len(rl_rows) == 128 and max(q_len[i] for i in rl_ids) <= 240
assert all(Counter(r["steps"] for r in group) == {2: 4, 3: 4} for group in packs(rl_rows, 8))

# Подмешиваем остальные задачи, сохраняя порядок pool. Ограничения длины действуют только для SFT.
mix = random.Random(SEED + 1)
mix.shuffle(other)
streams = [iter(pool)] * len(pool) + [iter(other)] * len(other)
mix.shuffle(streams)
candidates = []
for r in map(next, streams):
    r.update(prompt_tokens=q_len[r["id"]], answer_tokens=len(encode(" " + r["formula"])) + 1,
             pattern=" → ".join(re.findall(r"(\w+)\(", r["program"])), in_grpo=r["id"] in rl_ids)
    if r["prompt_tokens"] <= 480 and r["answer_tokens"] <= MAX_NEW:
        candidates.append(r)
by_id = {r["id"]: r for r in candidates}
assert len(by_id) == len(candidates) == 3103 and rl_ids <= by_id.keys()
def order_hash(rows):
    return hashlib.sha256("\n".join(r["id"] for r in rows).encode()).hexdigest()
assert order_hash(rl_rows + evaluation) == "3376f3f48f4609e05116a921bbe776b28555708e77bc010d086df6acaee58ea7"
assert order_hash(candidates) == "cfe6eefe6ebcec0cc7aeda038c326a8254a9259881826165c71075d38183f2ff"
print(f"Отбор для SFT — {len(candidates)}, для GRPO — {len(pool)}, тест — {len(evaluation)}")

example = next(r for r in pool if r["id"]=="APTV/2016/page_47.pdf-1")
print(prompt(example), example["formula"])


def describe(rows):
    steps = Counter(r["steps"] for r in rows)
    patterns = Counter(r["pattern"] for r in rows)
    return dict(unique=len({r["id"] for r in rows}), templates=len(patterns),
                by_steps={str(i):steps[i] for i in range(1,7)},
                overlap=sum(r["in_grpo"] for r in rows),
                prompt_tokens=sum(r["prompt_tokens"] for r in rows),
                answer_tokens=sum(r["answer_tokens"] for r in rows))

def distribution(rows):
    for key, title in [("steps","Действий"), ("pattern","Частые шаблоны")]:
        counts = Counter(r[key] for r in rows)
        items = sorted(counts.items()) if key=="steps" else counts.most_common(5)
        table([title,"Задач","Доля"],[(k,n,f"{n/len(rows):.1%}") for k,n in items])


def prepare_sft(choose_sft):
    global plan, sft_ids, sft_rows, selection
    def selection():
        return choose_sft(copy.deepcopy(candidates), N_SFT, SEED)

    plan = selection()
    assert isinstance(plan, list) and len(plan)==len(set(plan))==N_SFT, "Нужны 1 024 разных идентификатора."
    assert set(plan)<=by_id.keys() and plan==selection(), "Проверьте источник задач и воспроизводимость отбора."
    # Для экономии памяти объединим в батчи запросы близкой длины.
    batches = packs(sorted(plan, key=q_len.get), SFT_BATCH)
    rng = random.Random()
    rng.setstate(batch_rng_state)
    rng.shuffle(batches)
    sft_ids = [uid for batch in batches for uid in batch]
    sft_rows = [by_id[uid] for uid in sft_ids]
    sft_for_grpo = [r for r in sft_rows if r["steps"] in (2,3)]
    distribution(sft_rows)
    print("Общих вопросов с GRPO", describe(sft_rows)["overlap"])
    print("Пример", plan[0], by_id[plan[0]]["formula"])
    return sft_for_grpo


# Токенизатор может объединить перевод строки и закрывающую скобку в один токен.
stops = {EOS}
for ending in ("\n","\n\n","\r\n",")\n",")\n\n"," \n","%\n","%\n\n",")\r\n",")\n\n\n"):
    seq = encode(ending)
    if len(seq)==1: stops.add(seq[0])
STOP_IDS = sorted(stops)


RANK, ALPHA = 16, 32
class LowRank(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(RANK, base.in_features, device=device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, RANK, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.use_reference = False

    def forward(self, x):
        # У текущей и опорной моделей общие веса базового слоя и разные параметры LoRA.
        a, b = (self.ref_A, self.ref_B) if self.use_reference else (self.A, self.B)
        update = F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype))
        return self.base(x) + (ALPHA / RANK) * update


@torch.no_grad()
def generate(rows, copies=1):
    prompts = [prompt(r) for r in rows]
    sample = copies > 1
    enc = tok(prompts,add_special_tokens=False,return_tensors="pt",padding=True).to(device)
    options = dict(do_sample=sample,max_new_tokens=MAX_NEW,pad_token_id=EOS,
                   eos_token_id=STOP_IDS,use_cache=True,num_return_sequences=copies)
    if sample:
        options.update(temperature=1.,top_p=1.,top_k=0)
    ids = model.generate(**enc,**options)
    width = enc.input_ids.shape[1]
    actions = ids[:,width:].cpu().tolist()
    samples = []
    for row in actions:
        stop = next((i for i,t in enumerate(row) if t in stops),None)
        # Включаем в ответ первый токен завершения и отбрасываем последующие заполнители.
        used = row if stop is None else row[:stop+1]
        text = tok.decode(used,skip_special_tokens=True).split("\n",1)[0].strip()
        samples.append(dict(text=text,tokens=used,length=len(used)))
    return samples


def snapshot():
    return [p.detach().clone() for p in params]

@torch.no_grad()
def restore(weights, seed):
    for p, saved in zip(params, weights):
        p.copy_(saved)
    model.zero_grad(set_to_none=True)
    seed_all(seed)


def metrics(name):
    values = [calculate(t) for t in predictions[name]]
    hits = np.array([v==r["target"] for v,r in zip(values,evaluation)], dtype=int)
    return hits, sum(v is not None for v in values)

def evaluate(name):
    answers = {}
    for rows in packs(sorted(evaluation, key=lambda r:q_len[r["id"]]), 24):
        answers.update({r["id"]:s["text"] for r,s in zip(rows, generate(rows))})
    predictions[name] = [answers[r["id"]] for r in evaluation]
    hits, valid = metrics(name)
    print(f"{labels[name]} • вычислено {valid} формул • верно {hits.sum()}/{len(hits)} ({hits.mean():.1%})")


def load_model():
    global model, adapters, params, initial, predictions, histories, labels
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=dtype, attn_implementation="sdpa"
    ).to(device).eval().requires_grad_(False)
    seed_all(SEED)
    adapters = []
    for layer in model.model.layers:
        for key in ["q_proj", "v_proj"]:
            original = getattr(layer.self_attn, key)
            # Повторное выполнение ячейки заменяет адаптер, сохраняя исходную проекцию.
            original = getattr(original, "base", original)
            adapted = LowRank(original)
            setattr(layer.self_attn, key, adapted)
            adapters.append(adapted)

    params = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params)==1_081_344
    initial = snapshot()
    predictions, histories = {}, {}
    labels = dict(base="Исходная", sft="SFT", grpo="GRPO", data="Другой отбор", dr_grpo="Dr. GRPO")
    restore(initial, SEED)
    evaluate("base")


def action_logp(ids, attn, valid, head_fn):
    # Начинаем отсчёт позиций с первого токена запроса, пропуская заполнители слева.
    pos = (attn.cumsum(1) - 1).clamp_min(0)
    h = model.model(input_ids=ids, attention_mask=attn, position_ids=pos,
                    use_cache=False).last_hidden_state
    return head_fn(h, ids, valid, model.lm_head)

def make_optimizer(lr):
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=(device=="cuda" and dtype==torch.float16),
                                  init_scale=128.)
    return optimizer, scaler


def update_parameters(optimizer, scaler, backward):
    # При переполнении в FP16 повторяем обратный проход на том же батче.
    for _ in range(10):
        optimizer.zero_grad(set_to_none=True)
        record = backward()
        # Норму ограничиваем после восстановления исходного масштаба градиентов.
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params,1.0,foreach=False)
        if torch.isfinite(norm).item():
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            return record,float(norm)
        optimizer.zero_grad(set_to_none=True)
        if not scaler.is_enabled():
            break
        scaler.update()
    raise FloatingPointError("Проверьте маски, логарифмы вероятностей и нормировку потерь.")


def fit_sft(choose_sft, make_batch, sft_backward):
    global predictions, histories, sft_losses, trained_plan, sft_weights
    assert plan == choose_sft(copy.deepcopy(candidates), N_SFT, SEED), "Повторите отбор в разделе 1.1."
    restore(initial, SEED)
    predictions = {"base": predictions["base"]}
    histories, sft_losses, trained_plan = {}, [], None
    optimizer, scaler = make_optimizer(SFT_LR)

    for step, rows in enumerate(packs(sft_rows, SFT_BATCH), 1):
        batch = make_batch([make_example(row) for row in rows])
        loss, _ = update_parameters(optimizer, scaler, lambda: sft_backward(batch, scaler))
        sft_losses.append(loss.detach().item())
        if step % 16 == 0:
            print(f"Шаг {step} • средние потери {mean(sft_losses[-16:]):.4f}")

    assert len(sft_losses)==128 and any(m.B.detach().abs().max()>0 for m in adapters)
    sft_weights = snapshot()
    trained_plan = plan.copy()
    evaluate("sft")


class Trainer:
    def __init__(self, make_batch, action_logp, token_terms):
        self.make_batch = make_batch
        self.action_logp = action_logp
        self.token_terms = token_terms
        self.optimizer, self.scaler = make_optimizer(RL_LR)

    def sample(self, rows):
        samples = generate(rows, copies=G)
        groups = packs(samples, G)
        texts = [[s["text"] for s in group] for group in groups]
        batches = []
        for row, group in zip(rows, groups):
            q = encode(prompt(row))
            batch = self.make_batch([dict(q=q,a=s["tokens"]) for s in group])
            # Сначала выравниваем всю группу, затем делим её на части без перестановки.
            for j in range(0,G,MICRO):
                batches.append(tuple(x[j:j+MICRO] for x in batch))
        return texts, [s["length"] for s in samples], batches

    @torch.no_grad()
    def logps(self, batches, reference=False):
        model.set_attn_implementation("eager")
        for m in adapters:
            m.use_reference = reference
        try:
            return [self.action_logp(*b) for b in batches]
        finally:
            for m in adapters:
                m.use_reference = False

    def step(self, batches, old, ref, adv, reduce_fn):
        def backward():
            stats = torch.zeros(3, device=device)
            parts = adv.to(device).flatten().split(MICRO)
            for batch, prev, base, a in zip(batches, old, ref, parts, strict=True):
                new = self.action_logp(*batch)
                mask = batch[2]
                terms, kl = self.token_terms(new, prev, base, a, BETA)
                # Учитываем долю ответов в микробатче до накопления градиентов.
                loss = reduce_fn(terms, mask)
                self.scaler.scale(loss * len(a) / adv.numel()).backward()
                with torch.no_grad():
                    outside = ((new-prev).exp()-1).abs() > EPS_CLIP
                    stats += torch.stack([(kl*mask).sum(), (outside & mask).sum(), mask.sum()])
            return stats.tolist()
        (kl, outside, count), norm = update_parameters(self.optimizer, self.scaler, backward)
        return dict(kl=kl/count, outside=outside/count, norm=norm)


def reset_sft():
    assert "sft" in predictions and trained_plan == plan == selection(), "Повторите SFT на выбранных данных."
    restore(sft_weights, SEED+2)
    for m in adapters:
        m.ref_A, m.ref_B = m.A.detach().clone(), m.B.detach().clone()

def run_rl(name, rows, trainer, grpo_round, adv_fn, reduce_fn):
    if name!="grpo":
        assert "grpo" in histories, "Сначала выполните раздел 4."
    reset_sft()
    log = []
    for i, group in enumerate(packs(rows, N_PROMPTS),1):
        try:
            texts, lengths, rewards, updates = grpo_round(group, trainer, adv_fn, reduce_fn)
        finally:
            model.set_attn_implementation("sdpa")
        assert len(updates)==INNER and updates[0]["outside"]<1e-4, "Перед первым шагом new и old должны совпадать."
        mixed = (rewards.amax(1)!=rewards.amin(1)).float().mean()
        print(f"Раунд {i} • награда {rewards.mean():.1%} • смешанных групп {mixed:.1%}")
        log.append(dict(ids=[r["id"] for r in group], texts=texts, lengths=lengths,
                        rewards=rewards.tolist(), updates=updates))
    assert len(log)==ROUNDS
    if any(max(g)>min(g) for row in log for g in row["rewards"]):
        assert any(not torch.equal(p,q) for p,q in zip(params,sft_weights)), "Проверьте градиенты."
    evaluate(name)
    histories[name] = log


@torch.no_grad()
def probe_counts(rows, attempts=4):
    assert 2<=attempts<=8
    rows = list({r["id"]:r for r in rows}.values())
    reset_sft()
    # Для отбора используем отдельную серию генераций с фиксированным начальным значением генератора.
    seed_all(SEED+101)
    out = {}
    t = time.perf_counter()
    for group in packs(sorted(rows,key=lambda r:q_len[r["id"]]),8):
        responses = generate(group, copies=attempts)
        for r,answers in zip(group,packs(responses,attempts)):
            out[r["id"]] = sum(calculate(a["text"])==r["target"] for a in answers)
    print(f"Число пробных ответов {len(rows)*attempts} • время {time.perf_counter()-t:.1f} с")
    return out

def validate_plan(ids):
    train = {r["id"]:r for r in pool}
    assert isinstance(ids,list) and len(ids)==N_PROMPTS*ROUNDS, "Нужны 128 идентификаторов."
    assert all(isinstance(uid,str) and uid in train for uid in ids), "Используйте идентификаторы из списка pool для GRPO."
    assert ids!=[r["id"] for r in rl_rows], "Измените состав или порядок вопросов."
    assert all(len(set(g))==N_PROMPTS for g in packs(ids,N_PROMPTS)), "В пределах одного раунда все восемь вопросов должны быть разными."
    plan = [train[uid] for uid in ids]
    assert not {r["report"] for r in plan} & {r["report"] for r in evaluation}
    for title,items in [("Основная часть",rl_rows),("Дополнительный эксперимент",plan)]:
        print(title,"• разных вопросов",len({r["id"] for r in items}),
              "• два и три действия",dict(sorted(Counter(r["steps"] for r in items).items())),
              "• вхождений задач из выборки SFT",sum(r["id"] in set(sft_ids) for r in items))
        print("Задач на три действия по раундам",
              [sum(r["steps"]==3 for r in batch) for batch in packs(items,N_PROMPTS)])
    return plan


def pct(x):
    return f"{100*x:.1f}".replace(".",",")+" %"

def group_stats(name):
    matrix = np.array([row["rewards"] for row in histories[name]])
    assert matrix.shape==(ROUNDS,N_PROMPTS,G)
    # Последняя ось соответствует ответам на один и тот же вопрос.
    hits = matrix.sum(2)
    return matrix.mean((1,2)), (hits>0)&(hits<G)

def summarize(names):
    by_steps = np.array([r["steps"] for r in evaluation])
    rows = []
    for key in names:
        good,exe = metrics(key)
        per_step = [pct(good[by_steps==k].mean()) for k in (2,3)]
        rows.append([labels[key],exe,f"{good.sum()}/{len(evaluation)}",pct(good.mean()),*per_step])
    table(["Модель","Вычислено формул","Верных ответов","Точность","2 действия","3 действия"],rows)
    detail = []
    for name in names:
        if name not in histories:
            continue
        log = histories[name]
        rewards,mixed = group_stats(name)
        ids = [uid for r in log for uid in r["ids"]]
        length = mean(n for r in log for n in r["lengths"])
        detail.append([labels[name],len(set(ids)),f"{mixed.sum()}/{mixed.size}",
                       pct(rewards.mean()),f"{length:.1f}".replace(".",",")])
    table(["Обучение","Число разных вопросов","Смешанных групп","Средняя награда","Средняя длина ответа в токенах"],detail)


def show_case(number,names=("base","sft","grpo")):
    assert 1<=number<=len(evaluation)
    i = number-1
    r = evaluation[i]
    print(f"\n№ {number} • {r['id']}\n{r['facts']}\n{r['question']}")
    for key in names:
        text = predictions[key][i]
        value = calculate(text)
        print(labels[key],"•",text or "пустой ответ","→",value if value is not None else "не удалось вычислить")
    print("Эталон •",r["formula"],"→",r["target"])


def analyze(changes):
    assert changes(np.array([1,0,1]),np.array([0,1,1])) == ([2],[1],0)
    assert changes(np.array([0,0]),np.array([0,1])) == ([2],[],50)
    summarize(["base","sft","grpo"])
    for start, end in [("base","sft"), ("sft","grpo")]:
        a, b = metrics(start)[0], metrics(end)[0]
        fixed, lost, delta = changes(a,b)
        invalid = sum(calculate(predictions[start][i-1]) is None for i in fixed)
        print(f"{labels[start]} → {labels[end]} • {delta:+.2f} п. п. • исправлено {len(fixed)} • новых ошибок {len(lost)}")
        print(f"До исправления • не удалось вычислить {invalid} • неверное число {len(fixed)-invalid}")

    fig, (left,right) = plt.subplots(1,2,figsize=(11,3.5),layout="constrained")
    left.plot(range(1,len(sft_losses)+1),sft_losses)
    left.set(title="SFT",xlabel="Шаг",ylabel="Потери на токен")
    avg, mixed = group_stats("grpo")
    right.plot(range(1,ROUNDS+1), avg, "o-", label="Средняя награда")
    right.plot(range(1,ROUNDS+1), mixed.mean(1), "o-", label="Доля смешанных групп")
    right.set(title="GRPO", xlabel="Раунд", ylim=(-.05,1.05))
    right.legend()
    plt.show()
    both = (np.flatnonzero((a==0)&(b==0))+1).tolist()
    for number in (fixed[:1]+lost[:1]+both)[:2]:
        show_case(number)


def save(choose_sft, run_data=False, run_dr=False):
    assert "grpo" in histories and trained_plan == plan == choose_sft(copy.deepcopy(candidates), N_SFT, SEED), "Проверьте отбор и выполните основную часть."
    assert not run_data or "data" in histories, "Завершите раздел 6."
    assert not run_dr or "dr_grpo" in histories, "Завершите раздел 7."
    assert set(histories)==set(predictions)-{"base","sft"}
    summarize([name for name in labels if name in predictions])
    config = dict(model=MODEL_ID,seed=SEED,revision=REVISION,data_rev=DATA_REV,
                  sft_budget=N_SFT,sft_batch=SFT_BATCH,device=device,dtype=str(dtype),
                  lr_sft=SFT_LR,lr_rl=RL_LR,rounds=ROUNDS,group_size=G,
                  steps_per_round=INNER,limit=MAX_NEW,beta=BETA,clip=EPS_CLIP)
    report = dict(schema=3,config=config,sft_plan=plan,sft_ids=sft_ids,sft_summary=describe(sft_rows),
                  sft_loss=sft_losses,test_ids=[r["id"] for r in evaluation],
                  predictions=predictions,runs=histories)
    Path("results.json").write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    print("Сохранён файл results.json")


# Проверки на небольших примерах выполняются до обучения.


def check_batch(make_batch):
    ids, attn, valid = make_batch([dict(q=[7,8],a=[9,EOS]), dict(q=[1],a=[2,3,4])])
    assert ids.tolist()==[[7,8,9,EOS,EOS],[EOS,1,2,3,4]], "Проверьте стороны заполнения."
    assert attn.tolist()==[[1,1,1,1,0],[0,1,1,1,1]]
    assert valid.tolist()==[[True,True,False],[True,True,True]], "Учитывайте EOS в ответе."
    assert ids.dtype==attn.dtype==torch.long and valid.dtype==torch.bool
    assert all(x.device.type==device for x in (ids, attn, valid))
    print("Маски и границы ответов совпали.")


def check_logps(response_logps):
    h = torch.tensor([[[7.,0.,0.],[1.,2.,3.],[0.,0.,0.],[0.,6.,0.]]],requires_grad=True)
    def identity(x):
        assert x.shape==(1,2,3), "До проекции оставьте только нужные скрытые состояния."
        return x
    lp = response_logps(h,torch.tensor([[2,1,2,0]]),torch.tensor([[True,True]]),identity)
    torch.testing.assert_close(lp,torch.tensor([[-0.40760596,-math.log(3.)]]))
    grad, = torch.autograd.grad(lp.sum(), h)
    assert grad[0,1,2]>0 and grad[0,2,0]>0 and not grad[:,[0,3]].any()
    print("Вероятности и градиенты вычислены верно.")


def check_backward(make_batch, sft_loss, sft_backward):
    x = torch.tensor([[-1.,-2.,-30.],[-3.,-4.,-5.]], requires_grad=True)
    mask = torch.tensor([[True,True,False],[True,True,True]])
    loss = sft_loss(x,mask)
    torch.testing.assert_close(loss,torch.tensor(3.))
    torch.testing.assert_close(torch.autograd.grad(loss,x)[0],-mask.float()/5)
    class TestScaler:
        loss = None
        def scale(self, value):
            self.loss = value.detach()
            return 2*value

    model.zero_grad(set_to_none=True)
    test_scaler = TestScaler()
    trial = sft_backward(make_batch([dict(q=[7,8],a=[9,EOS])]), test_scaler)
    assert test_scaler.loss is not None, "Масштабируйте потери перед backward()."
    torch.testing.assert_close(trial, test_scaler.loss)
    assert any(p.grad is not None and p.grad.abs().max()>0 for p in params), "Градиенты LoRA не получены."
    model.zero_grad(set_to_none=True)
    print("Проверены функция потерь и обратный проход.")


def check_rewards(group_rewards, advantages):
    texts = [["0.29 / 0.25 - 1", "(0.29-0.25)/0.25", "0.16"], ["1/0","0+0","3-2"]]
    torch.testing.assert_close(group_rewards(texts,[0.16,0]), torch.tensor([[1.,1.,0.],[0.,1.,0.]]))
    same = torch.tensor([[1.,1.,1.,1.],[0.,0.,0.,0.]])
    torch.testing.assert_close(advantages(same),torch.zeros_like(same))
    r = torch.tensor([[1.,0.,0.,0.],[0.,1.,1.,1.]],dtype=torch.float64)
    a = advantages(r)
    assert a.shape==r.shape and a.dtype==r.dtype and a.device==r.device
    torch.testing.assert_close(a.mean(1),torch.zeros(2,dtype=r.dtype),atol=1e-8,rtol=0)
    torch.testing.assert_close(a[:,0],torch.tensor([3**.5,-3**.5],dtype=r.dtype),atol=5e-6,rtol=0)
    print("Проверены награды и преимущества.")


def check_objective(token_terms, reduce_grpo):
    def check_grpo():
        old = torch.full((2,3),-2.,requires_grad=True)
        ratio = torch.tensor([[1.5,.5,1.],[.5,1.5,1.]])
        new = (old.detach()+ratio.log()).requires_grad_()
        ref = new.detach().clone().requires_grad_()
        adv = torch.tensor([1.,-1.],requires_grad=True)
        values,k = token_terms(new,old,ref,adv,0.04)
        assert values.shape==k.shape==new.shape, "Для каждого токена верните вклад в потери и оценку KL."
        torch.testing.assert_close(values,torch.tensor([[-1.2,-.5,-1.],[.8,1.5,1.]]))
        torch.testing.assert_close(k,torch.zeros_like(k))
        mask = torch.tensor([[1,1,0],[1,1,1]],dtype=torch.bool)
        loss = reduce_grpo(values,mask)
        torch.testing.assert_close(loss,torch.tensor(.125))
        grads = torch.autograd.grad(loss,(new,old,ref,adv),allow_unused=True)
        assert all(g is None for g in grads[1:]), "Градиент должен проходить только через new."
        torch.testing.assert_close(grads[0],torch.tensor([[0.,-.125,0.],[0.,.25,1./6]]))

        # При нулевом преимуществе остаётся только штраф за отклонение от опорной модели.
        x = torch.tensor([[-2.,-3.]])
        cost,kl = token_terms(x,x,x+math.log(2.),torch.tensor([0.]),0.1)
        torch.testing.assert_close(kl,torch.full_like(x,1.-math.log(2.)))
        torch.testing.assert_close(cost,.1*kl)
    check_grpo()
    print("Проверены ограничение отношения вероятностей, оценка KL, маска и градиенты.")


def check_round(grpo_round, advantages, reduce_grpo):
    def check_grpo_round():
        rows = [{"target": 2}, {"target": 3}]
        texts = [["1 + 1"] + ["1 + 2"] * (G - 1) for _ in rows]
        expected = torch.tensor([[1.] + [0.] * (G - 1), [0.] + [1.] * (G - 1)])
        lengths, batches, calls = [[3] * G for _ in rows], object(), []
        def test_adv(rewards):
            calls.append("adv")
            return -advantages(rewards)  # Так заметим прямой вызов advantages вместо adv_fn.
        test_reduce = lambda values, valid: reduce_grpo(values, valid)
        class TestTrainer:
            def sample(self, questions):
                assert questions == rows and not calls, "Генерируйте ответы один раз в начале раунда"
                calls.append("sample")
                return texts, lengths, batches
            def logps(self, data, reference=False):
                assert data is batches
                calls.append("ref" if reference else "old")
                return -2 if reference else -1
            def step(self, data, old, ref, adv, reduce_fn):
                assert data is batches and (old, ref) == (-1, -2) and reduce_fn is test_reduce
                torch.testing.assert_close(adv, -advantages(expected))
                calls.append("step")
                return calls.count("step")
        answers, sizes, rewards, updates = grpo_round(rows, TestTrainer(), test_adv, test_reduce)
        assert sorted(calls[:4]) == ["adv", "old", "ref", "sample"] and calls[4:] == ["step"] * INNER, calls
        assert answers == texts and sizes == lengths and updates == [1, 2]
        torch.testing.assert_close(rewards, expected)
    check_grpo_round()

    print("Одна генерация, две оценки вероятностей и два шага оптимизатора.")


def check_normalization(dr_advantages, reduce_dr, reduce_grpo):
    def check_dr():
        r = torch.tensor([[1.,0.,0.,0.],[1.,1.,1.,1.]])
        torch.testing.assert_close(dr_advantages(r),torch.tensor([[.75,-.25,-.25,-.25],[0.,0.,0.,0.]]))
        mask = torch.tensor([[1,1,0,0],[1,1,1,1]],dtype=torch.bool)
        x = torch.ones(2,4,requires_grad=True)
        dr = reduce_dr(x,mask)
        torch.testing.assert_close(dr,torch.tensor(6/(2*MAX_NEW)))
        for fn in (reduce_grpo,reduce_dr):
            # По производной функции потерь определяем вес каждого токена при усреднении.
            g, = torch.autograd.grad(fn(x,mask),x)
            assert not g[~mask].any()
            print(fn.__name__,"• отношение весов токена в коротком и длинном ответах",float(g[0,0]/g[1,0]))
        torch.testing.assert_close(g[mask],torch.full((6,),1/(2*MAX_NEW)))
    check_dr()
