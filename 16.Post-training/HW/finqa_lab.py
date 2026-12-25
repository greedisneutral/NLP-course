"""Вспомогательные функции к заданию по дообучению Qwen2.5 на FinQA."""


import ast, copy, hashlib, json, math, operator, random, re
from collections import Counter
from pathlib import Path
from statistics import mean
from dataclasses import dataclass

import numpy as np
import torch
from types import FunctionType
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from transformers import AutoTokenizer, StoppingCriteria

SEED, MAX_NEW, SFT_BATCH = 336, 64, 8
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

def _fraction_program(program):
    """Перевод доли в проценты в конце программы FinQA можно опустить."""
    # В FinQA множитель 100 встречается с обеих сторон. Не затрагиваем, например,
    # перевод разности ставок из процентных пунктов в базисные.
    if len(program) >= 2 and program[-2][0] == "divide":
        op, a, b = program[-1]
        if op == "multiply" and {a, b} == {f"#{len(program) - 2}", "const_100"}:
            return program[:-1]
    # В части программ относительный прирост записан в виде 100(a/b) − 100.
    if len(program) == 3 and program[0][0] == "divide":
        for hundred in ("100", "const_100"):
            if program[1:] == [("multiply", "#0", hundred), ("subtract", "#1", hundred)]:
                return [program[0], ("subtract", "#0", "const_1")]
    return program


def _formula(program):
    results = []
    def expand(arg):
        if arg.startswith("#"):
            return results[int(arg[1:])]
        return "-1" if arg == "const_m1" else arg.removeprefix("const_")
    for op, a, b in program:
        results.append(f"({expand(a)} {symbols[op]} {expand(b)})")
    return results[-1][1:-1]


def prepare(rows, allowed_steps, training=False):
    for row in rows:
        qa, steps = row["qa"], len(row["qa"]["steps"])
        ops = re.findall(r"(\w+)\(", qa["program"])
        if steps not in allowed_steps or type(qa["exe_ans"]) not in (int, float) or set(ops) - symbols.keys():
            continue
        original = [(op, a.strip(), b.strip()) for op, a, b in
                    re.findall(r"(\w+)\(([^,()]+),\s*([^()]+)\)", qa["program"])]
        assert len(original) == steps and calculate(_formula(original)) == qa["exe_ans"], row["id"]
        # Сохраняем исходную группу сложности. Все этапы обучения и оценка
        # используют одну и ту же формулу с округлением только в самом конце.
        normalized = _fraction_program(original)
        program = qa["program"] if normalized == original else ", ".join(
            f"{op}({a}, {b})" for op, a, b in normalized)
        formula = _formula(normalized)
        target = calculate(formula)
        assert target is not None, row["id"]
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
                   target=target, steps=steps, formula_steps=len(normalized),
                   formula=formula, program=program, sources=sources)

evaluation = list(prepare(raw_test, (2, 3)))
train = list(prepare(raw_train, range(1, 7), training=True))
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
assert len(rl_ids) == len(rl_rows) == 128
assert all(Counter(r["steps"] for r in group) == {2: 4, 3: 4} for group in packs(rl_rows, 8))

# Подмешиваем остальные задачи, сохраняя порядок pool. Ограничения длины действуют только для SFT.
mix = random.Random(SEED + 1)
mix.shuffle(other)
streams = [iter(pool)] * len(pool) + [iter(other)] * len(other)
mix.shuffle(streams)
_mixed_rows = list(map(next, streams))

def order_hash(rows):
    return hashlib.sha256("\n".join(r["id"] for r in rows).encode()).hexdigest()
assert order_hash(rl_rows + evaluation) == "3376f3f48f4609e05116a921bbe776b28555708e77bc010d086df6acaee58ea7"
example = next(r for r in pool if r["id"] == "APTV/2016/page_47.pdf-1")


def index_data(prompt, encode, make_example):
    """Проверить разделение данных и вычислить длины с помощью функций из ноутбука."""
    global candidates, by_id, q_len
    test_prompts = {r["id"]: prompt(r) for r in evaluation}
    assert not set(map(prompt, _mixed_rows)).intersection(test_prompts.values()), (
        "В обучающей и тестовой выборках оказались одинаковые запросы. Проверьте функцию prompt.")
    lengths = {uid: len(encode(text)) for uid, text in test_prompts.items()}
    for row in train:
        pair = make_example(prompt(row), row["formula"])
        uid = row["id"]
        lengths[uid] = len(pair["q"])
        assert pair["a"] and pair["a"][-1] == EOS, "В конце эталонного ответа нужен EOS."
        row.update(prompt_tokens=lengths[uid], answer_tokens=len(pair["a"]))

    for row in _mixed_rows:
        row.update(pattern=" → ".join(re.findall(r"(\w+)\(", row["program"])), in_grpo=row["id"] in rl_ids)
    selected = [r for r in _mixed_rows if r["prompt_tokens"] <= 480 and r["answer_tokens"] <= MAX_NEW]
    assert max(lengths[uid] for uid in rl_ids) <= 240
    assert order_hash(selected) == "cfe6eefe6ebcec0cc7aeda038c326a8254a9259881826165c71075d38183f2ff", (
        "Изменился исходный набор задач. Проверьте шаблон и токенизацию в разделе 1.")
    assert len(selected) == 3103 and rl_ids <= {r["id"] for r in selected}
    candidates = selected
    by_id = {r["id"]: r for r in selected}
    q_len = lengths


def describe(rows):
    steps = Counter(r["steps"] for r in rows)
    patterns = Counter(r["pattern"] for r in rows)
    return dict(unique=len({r["id"] for r in rows}), templates=len(patterns),
                by_steps={str(i):steps[i] for i in range(1,7)},
                overlap=sum(r["in_grpo"] for r in rows),
                prompt_tokens=sum(r["prompt_tokens"] for r in rows),
                answer_tokens=sum(r["answer_tokens"] for r in rows))

def distribution(rows):
    for key, title in [("steps","Действий в FinQA"), ("pattern","Частые шаблоны")]:
        counts = Counter(r[key] for r in rows)
        items = sorted(counts.items()) if key=="steps" else counts.most_common(5)
        table([title,"Задач","Доля"],[(k,n,f"{n/len(rows):.1%}") for k,n in items])


# В отчёт попадают только завершённые запуски текущей сессии.
_runs = {}
_active_variant = None
_data_ids = None
sft_rows = []
sft_ids = []
plan = []
labels = dict(base="Исходная", sft="SFT", grpo="GRPO (раздел 4)",
              data="GRPO (раздел 6)", dr_grpo="Dr. GRPO (раздел 7)")


@dataclass(eq=False, repr=False)
class Result:
    name: str
    answers: list
    lengths: list

    def __repr__(self):
        return f"{labels[self.name]} • ответов на тесте {len(self.answers)}"


@dataclass(eq=False, repr=False)
class SFTResult(Result):
    weights: list
    losses: list
    seconds: float


@dataclass(eq=False, repr=False)
class RLResult(Result):
    history: list


def _require_current(run):
    assert isinstance(run, Result) and _runs.get(run.name) is run, (
        "Этот результат устарел. Повторите соответствующий запуск на текущих данных.")


def _clear_training():
    global _active_variant, _data_ids
    _active_variant = _data_ids = None
    for name in ("sft", "grpo", "data", "dr_grpo"):
        _runs.pop(name, None)


def prepare_sft(choose_sft, training_order):
    """Проверить отбор и вернуть задачи в порядке обучения."""
    global plan, sft_ids, sft_rows, selection
    previous = plan
    plan = []
    sft_rows = []
    def selection():
        return choose_sft(copy.deepcopy(candidates), SEED)

    chosen = selection()
    assert isinstance(chosen, list), "Верните список идентификаторов из поля id."
    assert 1 <= len(chosen) <= len(candidates), f"Выберите от одной до {len(candidates)} задач из lab.candidates."
    assert all(isinstance(uid, str) and uid in by_id for uid in chosen), "В списке должны быть только значения поля id из lab.candidates."
    assert len(set(chosen)) == len(chosen), "В выборке есть повторы. Выбирайте задачи без возвращения."
    assert chosen == selection(), "При повторном вызове choose_sft изменился состав или порядок задач. Проверьте использование seed."

    ordered = training_order([by_id[uid] for uid in chosen])
    ids = [row["id"] for row in ordered]
    assert len(ids) == len(chosen) and set(ids) == set(chosen), (
        "После формирования батчей каждая отобранная задача должна встретиться ровно один раз.")
    if chosen != previous or ids != sft_ids:
        _clear_training()
    plan, sft_ids, sft_rows = chosen.copy(), ids, ordered
    summary = describe(sft_rows)
    distribution(sft_rows)
    print(f"Для SFT выбрано {len(sft_rows)} из {len(candidates)} задач.")
    print(f"Шагов за эпоху — {math.ceil(len(plan)/SFT_BATCH)} • токенов в запросах — {summary['prompt_tokens']} • в ответах — {summary['answer_tokens']}")
    print(f"Вопросов, общих для SFT и GRPO из раздела 4, — {summary['overlap']} из {len(rl_rows)}.")
    return sft_rows


# В словаре Qwen символ Ċ обозначает байт перевода строки, в том числе внутри токенов вроде «))Ċ».
newline = tok.convert_ids_to_tokens(tok.encode("\n", add_special_tokens=False)[0])
stops = {EOS} | {i for token, i in tok.get_vocab().items() if newline in token}
STOP_IDS = sorted(stops)


class StopAtNewline(StoppingCriteria):
    def __init__(self, vocab_size, device):
        # У модели больше выходных позиций, чем записей в словаре токенизатора.
        self.mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
        self.mask[STOP_IDS] = True

    def __call__(self, input_ids, scores, **kwargs):
        return self.mask[input_ids[:, -1]]


def decode_answers(actions):
    """Отбросить заполнители после первого EOS или токена с переводом строки."""
    samples = []
    for row in actions:
        stop = next((i for i, t in enumerate(row) if t in stops), None)
        used = row if stop is None else row[:stop + 1]
        text = tok.decode(used, skip_special_tokens=True).split("\n", 1)[0].strip()
        samples.append(dict(text=text, tokens=used, length=len(used)))
    return samples


def metrics(run):
    values = [calculate(t) for t in run.answers]
    hits = np.array([v == r["target"] for v, r in zip(values, evaluation, strict=True)], dtype=int)
    return hits, sum(v is not None for v in values)


def _test_answers(generate, prompts=None):
    # Храним длину до декодирования, включая токен, на котором закончилась генерация.
    answers = {}
    for rows in packs(sorted(evaluation, key=lambda r:q_len[r["id"]]), 24):
        if prompts is None:
            outputs = generate(rows)
        else:
            outputs = generate(rows, prompts=[prompts[r["id"]] for r in rows])
        answers.update((r["id"], out) for r, out in zip(rows, outputs, strict=True))
    ordered = [answers[r["id"]] for r in evaluation]
    return [out["text"] for out in ordered], [out["length"] for out in ordered]


def evaluate(name, generate, **fields):
    """Сохранить ответы в порядке тестовых вопросов только после завершения оценки."""
    if name == "base":
        _clear_training()
        _runs.pop("base", None)
    answers, lengths = _test_answers(generate)
    result_type = {"base": Result, "sft": SFTResult}.get(name, RLResult)
    result = result_type(name, answers, lengths, **fields)
    hits, valid = metrics(result)
    print(f"{labels[name]} • вычислено {valid} формул • верно {hits.sum()}/{len(hits)} ({hits.mean():.1%})")
    if name == "sft":
        print(f"Обучение без оценки • {result.seconds:.1f} с • средняя длина ответа на тесте {mean(lengths):.1f} токена")
    _runs[name] = result
    return result


def _check_selection(rows):
    assert plan and rows is sft_rows and [r["id"] for r in rows] == sft_ids and plan == selection(), (
        "Состав выборки изменился. Повторите отбор в разделе 1.1.")


def start_sft(rows):
    """Проверить выборку и очистить журнал перед обучением из раздела 3.4."""
    _check_selection(rows)
    assert "base" in _runs, "Сначала загрузите и оцените исходную модель в разделе 2."
    _clear_training()


def check_epoch_result(losses, params, initial):
    assert len(losses) == math.ceil(len(plan)/SFT_BATCH), "Нужно по одному шагу на каждый батч, включая неполный."
    assert all(math.isfinite(x) and x >= 0 for x in losses), "Проверьте значения потерь при SFT."
    assert any(not torch.equal(p, q) for p, q in zip(params, initial)), (
        "Параметры LoRA не изменились. Проверьте обратный проход и шаг оптимизатора.")


def check_base_sft(sft):
    assert isinstance(sft, SFTResult) and _runs.get("sft") is sft, (
        "Для этого запуска нужен адаптер из раздела 3.4, обученный на текущей выборке.")
    _check_selection(sft_rows)


def _read_formula(extract_formula, text, mode):
    result = extract_formula(text, mode)
    if result is None:
        return ""
    if not isinstance(result, str):
        raise TypeError("Функция extract_formula должна возвращать строку с формулой или None.")
    return result.strip()


def check_modes(rows, test_modes):
    """Сбросить предыдущее сравнение и проверить названия режимов."""
    global _active_variant
    _active_variant = None
    _check_selection(rows)
    if not isinstance(test_modes, (list, tuple)) or not test_modes:
        raise ValueError('Укажите режимы оценки списком, например ["plan"].')
    if not all(isinstance(m, str) and m.strip() and m != "SFT" for m in test_modes) or len(set(test_modes)) != len(test_modes):
        raise ValueError("Названия режимов должны быть разными непустыми строками. Название SFT занято.")


def check_target(pair, index):
    if not isinstance(pair, (tuple, list)) or len(pair) != 2 or not all(isinstance(x, str) and x.strip() for x in pair):
        raise ValueError(f"В примере {index} функция make_target должна вернуть две строки (mode, answer).")
    mode, answer = pair
    answer = answer.strip()
    if "\n" in answer or "\r" in answer:
        raise ValueError(f"Пример {index}. Запишите решение в одну строку. Генерация останавливается на переводе строки.")
    return mode, answer


def check_prompt(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Функция make_prompt должна возвращать непустую строку.")
    return text


def check_variant(records, examples, prompts, extract_formula):
    """Проверить эталонные решения и показать первый пример каждого формата."""
    global _active_variant
    counts = Counter()
    assert len(records) == len(examples) == len(sft_rows), "Используйте каждую задачу из раздела 3.4 ровно один раз."
    for index, (row, record) in enumerate(zip(sft_rows, records, strict=True)):
        mode, text, answer = record
        formula = _read_formula(extract_formula, answer, mode)
        if calculate(formula) != row["target"]:
            raise ValueError(f"Пример {index} ({row['id']}). Из ответа {answer!r} извлечена формула {formula!r}. "
                             "Её результат не совпадает с эталоном. Проверьте make_target и extract_formula.")
        if not counts[mode]:
            print(f"Режим {mode}\n{text}\nЦелевой ответ • {answer}\nИтоговая формула • {formula}\n")
        counts[mode] += 1

    test_modes = list(prompts)
    missing = [mode for mode in test_modes if mode not in counts]
    if missing:
        raise ValueError(f"В обучающей выборке нет примеров для режимов {missing}. "
                         "Сверьте названия в make_target и test_modes и распределение примеров по режимам.")
    if set(counts) - set(test_modes):
        print("При оценке будут использованы только режимы из test_modes. "
              "Если вы сравниваете два режима ответа, укажите оба.")
    long = sum(len(x["a"]) > MAX_NEW for x in examples)
    if long:
        print(f"У {long} обучающих ответов длина с EOS превышает лимит генерации в {MAX_NEW} токена. "
              "Обучающие ответы сохраняются целиком. Подумайте, можно ли сократить запись.")
    print("Число обучающих примеров по режимам", dict(counts))
    if len(test_modes) == 2 and prompts[test_modes[0]] == prompts[test_modes[1]]:
        raise ValueError("Для обоих режимов получились одинаковые запросы. Укажите в make_prompt, "
                         "в каком виде модель должна записать ответ в каждом режиме.")
    _active_variant = dict(ids=sft_ids.copy(), examples=examples, prompts=prompts, extract=extract_formula)
    return _active_variant


def start_variant(sft, variant):
    check_base_sft(sft)
    assert variant is not None and variant is _active_variant and variant["ids"] == sft_ids, (
        "Повторите подготовку примеров в разделе 3.5 для текущего запуска.")
    variant.pop("comparison", None)


def compare_sft(sft, variant, generate, seconds):
    """Оценить уже обученный адаптер во всех выбранных режимах."""
    check_base_sft(sft)
    assert variant is not None and variant is _active_variant, "Повторите подготовку в разделе 3.5."
    result = {"SFT": dict(texts=sft.answers.copy(), formulas=sft.answers.copy(),
                          lengths=sft.lengths.copy(), seconds=sft.seconds)}
    for mode, prompts in variant["prompts"].items():
        texts, lengths = _test_answers(generate, prompts)
        formulas = [_read_formula(variant["extract"], t, mode) for t in texts]
        result[mode] = dict(texts=texts, formulas=formulas, lengths=lengths, seconds=seconds)
    rows = []
    steps = np.array([r["steps"] for r in evaluation])
    for name, run in result.items():
        correct = np.array([calculate(f) == r["target"] for f, r in zip(run["formulas"], evaluation, strict=True)])
        run["correct"] = correct.tolist()
        rows.append([name, pct(correct.mean()), pct(correct[steps==2].mean()), pct(correct[steps==3].mean()),
                     f"{mean(run['lengths']):.1f}", f"{run['seconds']:.1f}"])
    table(["Вариант", "Точность", "2 действия в FinQA", "3 действия в FinQA", "Средняя длина, токены", "Обучение, с"], rows)
    variant["comparison"] = result
    return result


def show_sft_case(comparison, number=None):
    """Показать полные ответы и выделенные формулы для одного тестового вопроса."""
    assert _active_variant and comparison is not None and _active_variant.get("comparison") is comparison, (
        "Для разбора примера повторите сравнение на текущих данных с помощью lab.compare_sft.")
    if number is None:
        number = next((i + 1 for i in range(len(evaluation))
                       if len({v["correct"][i] for v in comparison.values()}) > 1), 1)
    assert 1 <= number <= len(evaluation), f"Укажите номер от 1 до {len(evaluation)}."
    i = number - 1
    row = evaluation[i]
    print(f"№ {number} • {row['id']}\n{row['facts']}\n{row['question']}")
    for name, run in comparison.items():
        formula = run["formulas"][i]
        print(name, "•", run["texts"][i] or "пустой ответ", "•", formula or "формула не выделена",
              "→", calculate(formula))
    print("Эталон •", row["formula"], "→", row["target"])


def start_rl(name, rows, sft):
    """Сверить список вопросов и сбросить предыдущий журнал этого запуска."""
    check_base_sft(sft)
    assert name in ("grpo", "data", "dr_grpo"), "Проверьте имя запуска в ячейке обучения."
    _runs.pop(name, None)
    if name == "data":
        assert _data_ids is not None and tuple(r["id"] for r in rows) == _data_ids, (
            "Повторите подготовку вопросов в разделе 6.")
    else:
        assert [r["id"] for r in rows] == [r["id"] for r in rl_rows], "Используйте вопросы из lab.rl_rows."


def _checked_advantages(fn, rewards):
    # Награды после вычисления преимуществ нужны для анализа и записи в журнал.
    inputs = rewards.clone()
    result = fn(inputs)
    assert inputs.dtype == rewards.dtype and inputs.device == rewards.device and torch.equal(inputs, rewards), (
        f"Функция {fn.__name__} изменила rewards. Верните преимущества в новом тензоре. "
        "Сохраните исходные нули и единицы для расчёта средней награды и доли смешанных групп.")
    return result


def round_record(number, rows, texts, lengths, rewards, updates):
    """Проверить размеры результатов одного раунда и записать их в журнал."""
    assert len(updates) == INNER, f"За раунд необходимо выполнить {INNER} обновления."
    assert len(texts) == len(rows) and all(len(group) == G for group in texts), "Проверьте группировку ответов."
    assert len(lengths) == len(rows) * G, "Для каждого ответа нужна его длина в токенах."
    assert rewards.shape == (len(rows), G) and ((rewards == 0) | (rewards == 1)).all(), (
        "Сохраните матрицу исходных наград, по одной строке на вопрос.")
    expected = [[int(calculate(text) == row["target"]) for text in group]
                for row, group in zip(rows, texts, strict=True)]
    assert rewards.tolist() == expected, "Награды не совпадают с ответами. Проверьте group_rewards и сохраните исходные награды."
    mixed = (rewards.amax(1) != rewards.amin(1)).float().mean()
    print(f"Раунд {number} • награда {rewards.mean():.1%} • смешанных групп {mixed:.1%}")
    return dict(ids=[r["id"] for r in rows], texts=texts, lengths=lengths,
                rewards=rewards.tolist(), updates=updates)


def check_history(log, rows, params, sft):
    assert len(log) == ROUNDS, f"В журнале {len(log)} раундов. Ожидалось {ROUNDS}."
    assert [r["ids"] for r in log] == [[r["id"] for r in group] for group in packs(rows, N_PROMPTS)], (
        "Проверьте порядок вопросов и границы раундов.")
    if any(max(g) > min(g) for row in log for g in row["rewards"]):
        assert any(not torch.equal(p, q) for p, q in zip(params, sft.weights)), "Проверьте градиенты."


def prepare_plan(choose_plan):
    """Вызвать правило студента. Предыдущий эксперимент действителен только при том же порядке."""
    global _data_ids
    previous = _data_ids
    _data_ids = None
    try:
        ids = choose_plan(copy.deepcopy(pool), copy.deepcopy(rl_rows), SEED)
        rows = validate_plan(ids)
        _data_ids = tuple(ids)
        return rows
    finally:
        if _data_ids != previous and _runs.pop("data", None) is not None:
            print("План изменился. Для включения раздела 6 в отчёт повторите обучение на новых вопросах.")


def validate_plan(ids):
    train = {r["id"]:r for r in pool}
    assert isinstance(ids, list) and len(ids) == N_PROMPTS * ROUNDS, (
        f"Верните список из {ROUNDS * N_PROMPTS} идентификаторов, по {N_PROMPTS} на каждый из {ROUNDS} раундов.")
    assert all(isinstance(uid,str) and uid in train for uid in ids), "Используйте идентификаторы из списка lab.pool для GRPO."
    assert ids!=[r["id"] for r in rl_rows], "Измените состав или порядок вопросов."
    assert all(len(set(g))==N_PROMPTS for g in packs(ids,N_PROMPTS)), "В пределах одного раунда все восемь вопросов должны быть разными."
    plan = [train[uid] for uid in ids]
    assert not {r["report"] for r in plan} & {r["report"] for r in evaluation}, "Для GRPO доступны только обучающие отчёты из lab.pool."
    for title,items in [("GRPO (раздел 4)",rl_rows),("GRPO (раздел 6)",plan)]:
        print(title,"• разных вопросов",len({r["id"] for r in items}),
              "• два и три действия в FinQA",dict(sorted(Counter(r["steps"] for r in items).items())),
              "• вхождений задач из выборки SFT",sum(r["id"] in set(sft_ids) for r in items))
        print("Задач на три действия в FinQA по раундам",
              [sum(r["steps"]==3 for r in batch) for batch in packs(items,N_PROMPTS)])
    return plan


def pct(x):
    return f"{100*x:.1f}".replace(".",",")+" %"

def group_stats(run):
    matrix = np.array([row["rewards"] for row in run.history])
    assert matrix.shape==(ROUNDS,N_PROMPTS,G), "Проверьте, что в журнале сохранены награды за все ответы в каждом раунде."
    # Последняя ось соответствует ответам на один и тот же вопрос.
    hits = matrix.sum(2)
    return hits, (hits > 0) & (hits < G)

def summarize(*runs):
    by_steps = np.array([r["steps"] for r in evaluation])
    rows = []
    for run in runs:
        _require_current(run)
        key = run.name
        good,exe = metrics(run)
        per_step = [pct(good[by_steps==k].mean()) for k in (2,3)]
        rows.append([labels[key],exe,f"{good.sum()}/{len(evaluation)}",pct(good.mean()),*per_step])
    table(["Модель","Вычислено формул","Верных ответов","Точность","2 действия в FinQA","3 действия в FinQA"],rows)
    detail = []
    for run in runs:
        if not isinstance(run, RLResult):
            continue
        name, log = run.name, run.history
        hits, mixed = group_stats(run)
        ids = [uid for r in log for uid in r["ids"]]
        length = mean(n for r in log for n in r["lengths"])
        detail.append([labels[name], len(set(ids)), int((hits == 0).sum()), int(mixed.sum()),
                       int((hits == G).sum()), pct(hits.mean() / G), f"{length:.1f}".replace(".", ",")])
    if detail:
        table(["Обучение", "Разных вопросов", "Все ответы неверны", "Смешанные группы",
               "Все ответы верны", "Средняя награда", "Средняя длина ответа в токенах"], detail)


def show_case(number,names=("base","sft","grpo")):
    assert 1<=number<=len(evaluation), f"Укажите номер задачи от 1 до {len(evaluation)} включительно."
    i = number-1
    r = evaluation[i]
    print(f"\n№ {number} • {r['id']}\n{r['facts']}\n{r['question']}")
    for key in names:
        text = _runs[key].answers[i]
        value = calculate(text)
        print(labels[key],"•",text or "пустой ответ","→",value if value is not None else "не удалось вычислить")
    print("Эталон •",r["formula"],"→",r["target"])


def analyze(base, sft, grpo, changes):
    assert changes(np.array([1,0,1]),np.array([0,1,1])) == ([2],[1],0), (
        "Проверьте порядок списков и нумерацию с единицы. Вторая задача исправлена, в первой появилась ошибка.")
    assert changes(np.array([0,0]),np.array([0,1])) == ([2],[],50), (
        "Изменение точности выражается в процентных пунктах. Один дополнительный верный ответ из двух даёт прирост на 50 п. п.")
    assert (base.name, sft.name, grpo.name) == ("base", "sft", "grpo"), (
        "В разделе 5 сопоставьте исходную модель, SFT и GRPO из раздела 4.")
    summarize(base, sft, grpo)
    for start, end in [(base, sft), (sft, grpo)]:
        a, b = metrics(start)[0], metrics(end)[0]
        fixed, lost, delta = changes(a,b)
        invalid = sum(calculate(start.answers[i-1]) is None for i in fixed)
        print(f"{labels[start.name]} → {labels[end.name]} • {delta:+.2f} п. п. • исправлено {len(fixed)} • новых ошибок {len(lost)}")
        print(f"До исправления • не удалось вычислить {invalid} • неверное число {len(fixed)-invalid}")

    fig, (left,right) = plt.subplots(1,2,figsize=(11,3.5),layout="constrained")
    left.plot(range(1,len(sft.losses)+1),sft.losses, marker="o" if len(sft.losses) == 1 else None)
    left.set(title="SFT",xlabel="Шаг",ylabel="Потери на токен")
    hits, mixed = group_stats(grpo)
    avg = hits.mean(axis=1) / G
    right.plot(range(1,ROUNDS+1), avg, "o-", label="Средняя награда")
    right.plot(range(1,ROUNDS+1), mixed.mean(1), "o-", label="Доля смешанных групп")
    right.set(title="GRPO", xlabel="Раунд", ylim=(-.05,1.05))
    right.legend()
    plt.show()
    both_wrong = (np.flatnonzero((a==0)&(b==0))+1).tolist()
    print("Номера тестовых задач при сравнении SFT и GRPO (до пяти примеров в каждой группе)")
    print("Исправлены (fixed)", fixed[:5])
    print("Новые ошибки (lost)", lost[:5])
    print("Обе модели ошиблись (both_wrong)", both_wrong[:5])
    for number in (fixed[:1]+lost[:1]+both_wrong)[:2]:
        show_case(number)
    return fixed, lost, both_wrong


def save(choose_sft):
    assert "base" in _runs, "Сначала оцените исходную модель в разделе 2."
    assert plan and plan == choose_sft(copy.deepcopy(candidates), SEED), (
        "Выборка SFT изменилась. Проверьте отбор в разделе 1.1.")
    _check_selection(sft_rows)
    if "data" in _runs:
        recorded = tuple(uid for row in _runs["data"].history for uid in row["ids"])
        assert recorded == _data_ids, "Порядок вопросов изменился. Повторите обучение в разделе 6."
    summarize(*(_runs[name] for name in labels if name in _runs))
    predictions = {name: run.answers for name, run in _runs.items()}
    histories = {name: run.history for name, run in _runs.items() if isinstance(run, RLResult)}
    config = dict(model=MODEL_ID,seed=SEED,revision=REVISION,data_rev=DATA_REV,
                  sft_budget=len(plan),sft_batch=SFT_BATCH,device=device,dtype=str(dtype),
                  lr_sft=SFT_LR,lr_rl=RL_LR,rounds=ROUNDS,group_size=G,
                  steps_per_round=INNER,limit=MAX_NEW,beta=BETA,clip=EPS_CLIP)
    report = dict(schema=4,config=config,sft_plan=plan,sft_ids=sft_ids,sft_summary=describe(sft_rows),
                  sft_loss=_runs["sft"].losses if "sft" in _runs else [],test_ids=[r["id"] for r in evaluation],
                  predictions=predictions,runs=histories)
    Path("results.json").write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    print("Сохранён файл results.json")


# Проверки на небольших примерах выполняются до обучения.


def _check_close(actual, expected, hint, **kwargs):
    torch.testing.assert_close(actual, expected, msg=lambda details: f"{hint}\n{details}", **kwargs)


def check_batch(make_batch):
    examples = [dict(q=[7, 8], a=[9, EOS]), dict(q=[1], a=[2, 3, 4])]
    batch = make_batch(examples)
    assert isinstance(batch, (tuple, list)) and len(batch) == 3, "Верните три тензора в порядке ids, attn, valid."
    assert all(isinstance(t, torch.Tensor) for t in batch), "Преобразуйте ids, attn и valid в тензоры PyTorch."
    ids, attn, valid = batch
    assert ids.shape == attn.shape == (2, 5), "Для двух запросов длиной до 2 и ответов длиной до 3 нужны ids и attn размера [2, 5]."
    assert valid.shape == (2, 3), "Маска valid относится только к ответам. В этом батче её размер равен [2, 3]."
    assert ids.tolist() == [[7,8,9,EOS,EOS], [EOS,1,2,3,4]], (
        "В ids дополните запросы слева, ответы справа. Сохраните все токены из a, даже если в конце нет EOS.")
    assert attn.tolist() == [[1,1,1,1,0], [0,1,1,1,1]], (
        "Проверьте attn. В первой строке два соседних EOS. Первый завершает ответ и получает 1, второй заполняет строку и получает 0.")
    assert valid.tolist() == [[True,True,False], [True,True,True]], (
        "Проверьте valid. В первом ответе два токена с учётом EOS, во втором три. Отмечайте позиции по длине a.")
    assert ids.dtype == attn.dtype == torch.long and valid.dtype == torch.bool, (
        "Используйте torch.long для ids и attn и torch.bool для valid.")
    assert all(t.device.type == device for t in batch), f"Поместите все три тензора на устройство lab.device ({device})."
    print("Маски и границы ответов совпали.")


def check_logps(response_logps):
    h = torch.tensor([[[7.,0.,0.],[1.,2.,3.],[0.,0.,0.],[0.,6.,0.]]], requires_grad=True)
    projected = False
    def identity(x):
        nonlocal projected
        projected = True
        assert x.shape in ((1, 2, 3), (2, 3)), (
            "Перед вызовом head выберите только состояния для позиций ответа. "
            "Ожидается форма [B, L, H] или [B * L, H].")
        _check_close(x.reshape(1, 2, 3), h[:, 1:3],
                     "В head должны поступать состояния непосредственно перед токенами ответа.")
        return x
    lp = response_logps(h, torch.tensor([[2,1,2,0]]), torch.tensor([[True,False]]), identity)
    assert projected, "Передайте выбранные скрытые состояния в head."
    _check_close(lp, torch.tensor([[-0.40760596, -math.log(3.)]]),
                 "Проверьте сдвиг на один токен. Для позиций 2 и 3 нужны состояния 1 и 2. Верните оба значения до применения маски.")
    assert lp.requires_grad, "Сохраните связь логарифмов вероятностей со скрытыми состояниями для обратного прохода."
    grad, = torch.autograd.grad(lp.sum(), h)
    assert grad[0,1,2] > 0 and grad[0,2,0] > 0 and not grad[:,[0,3]].any(), (
        "Градиенты должны проходить через состояния перед предсказываемыми токенами, в данном примере через позиции 1 и 2.")
    print("Вероятности и градиенты вычислены верно.")


def check_backward(make_batch, sft_loss, sft_backward, model):
    x = torch.tensor([[-1.,-2.,-30.],[-3.,-4.,-5.]], requires_grad=True)
    mask = torch.tensor([[True,True,False],[True,True,True]])
    loss = sft_loss(x, mask)
    _check_close(loss, torch.tensor(3.), "В sft_loss усредните отрицательные логарифмы вероятностей по пяти токенам. Позиция с −30 исключена маской.")
    assert loss.requires_grad, "Верните потери как тензор, сохранив связь с logps для обратного прохода."
    _check_close(torch.autograd.grad(loss, x)[0], -mask.float()/5,
                 "Все пять токенов ответа должны иметь одинаковый вес. У заполнителя градиент равен нулю.")

    class TestScaler:
        scaled = None

        def scale(self, outputs):
            assert self.scaled is None, "Масштабируйте потери один раз на батч."
            assert isinstance(outputs, torch.Tensor) and outputs.ndim == 0 and outputs.requires_grad, (
                "Передайте в scaler.scale скалярный тензор потерь, сохранив связь с моделью.")
            # В одном проходе проверим градиенты по обе стороны умножения на 2.
            self.loss = outputs
            self.original = outputs.detach().clone()
            self.scaled = 2 * outputs
            self.loss.retain_grad()
            self.scaled.retain_grad()
            return self.scaled

    model.zero_grad(set_to_none=True)
    test_scaler = TestScaler()
    try:
        trial = sft_backward(make_batch([dict(q=[7,8],a=[9,EOS])]), test_scaler)
        assert test_scaler.scaled is not None, "Масштабируйте потери перед backward()."
        hint = "Вызовите backward() для тензора, который вернул scaler.scale(loss)."
        assert test_scaler.scaled.grad is not None and test_scaler.loss.grad is not None, hint
        _check_close(test_scaler.scaled.grad, torch.ones_like(test_scaler.scaled), hint)
        _check_close(test_scaler.loss.grad, torch.full_like(test_scaler.loss, 2.), hint)
        assert isinstance(trial, torch.Tensor) and trial.ndim == 0, (
            "Из sft_backward верните скалярный тензор loss до масштабирования. Вызывать loss.item() не нужно.")
        _check_close(trial, test_scaler.original, "Из sft_backward верните исходный тензор потерь до масштабирования.")
        assert any(p.grad is not None and p.grad.abs().max()>0 for p in model.parameters() if p.requires_grad), (
            "Градиенты LoRA не получены. Вызовите backward() для масштабированных потерь и оставьте градиенты для шага оптимизатора.")
    finally:
        model.zero_grad(set_to_none=True)
    print("Проверены функция потерь и обратный проход.")


def _with_examples(fn, **replacements):
    """Проверить цикл на коротких примерах, оставив состояние ноутбука без изменений."""
    return FunctionType(fn.__code__, {**fn.__globals__, **replacements}, fn.__name__,
                        fn.__defaults__, fn.__closure__)


def check_epoch(sft_epoch):
    opt, scale = object(), object()
    batches = [[1, 2], [3, 4], [5]]
    seen = []

    def step(batch, optimizer, scaler):
        assert opt is optimizer and scale is scaler, "Используйте один оптимизатор и один scaler всю эпоху."
        assert isinstance(batch, tuple), "Передайте в sft_step результат make_batch."
        seen.append(list(batch))
        return float(sum(batch))

    trial = _with_examples(sft_epoch, make_batch=lambda examples: tuple(examples), sft_step=step)
    losses = trial(batches, opt, scale)
    assert seen == [[1, 2], [3, 4], [5]], "Обработайте батчи по порядку, включая неполный."
    assert losses == [3., 7., 5.], "Верните список потерь по шагам в порядке обучения."
    print("Проверены порядок батчей, последний неполный батч и запись потерь.")


def check_loop(run_rounds):
    from types import SimpleNamespace
    groups = [[{"id": j}] for j in range(3)]
    instance, advantage, reduce = object(), object(), object()
    seen = []

    def one_round(rows, trainer, adv_fn, reduce_fn):
        assert (trainer, adv_fn, reduce_fn) == (instance, advantage, reduce), (
            "Передавайте в grpo_round один и тот же trainer и обе функции из аргументов run_rounds.")
        seen.append(rows[0]["id"])
        return rows, len(seen), advantage, reduce

    def record(number, rows, texts, lengths, rewards, updates):
        assert (number, rows, texts, lengths, rewards, updates) == (
            len(seen), groups[number-1], rows, number, advantage, reduce), (
            "В lab.round_record передайте номер раунда с единицы, вопросы и четыре результата grpo_round.")
        return {"round": number}

    trial = _with_examples(run_rounds, grpo_round=one_round, lab=SimpleNamespace(round_record=record))
    history = trial(groups, instance, advantage, reduce)
    assert seen == [0, 1, 2], "Вызовите grpo_round по одному разу на каждую группу вопросов."
    assert history == [{"round": i} for i in range(1, 4)], "Верните журнал всех раундов по порядку."
    print("Проверены порядок раундов, передача функций и запись результатов.")


def check_rewards(group_rewards, advantages):
    texts = [["0.29 / 0.25 - 1", "(0.29-0.25)/0.25", "0.16"], ["1/0","0+0","3-2"]]
    _check_close(group_rewards(texts, [0.16, 0]), torch.tensor([[1.,1.,0.],[0.,1.,0.]]),
                 "В group_rewards сравните каждую формулу с числом для её вопроса. Значение None даёт награду 0, а результат 0 может быть верным. Нужен тензор float32 на CPU.")
    _check_close(group_rewards([["55 / 100", "55% + 0", "55 + 0"]], [0.55]),
                 torch.tensor([[1., 1., 0.]]),
                 "Сравнивайте результат с эталоном в тех же единицах. Запись 55% означает 0.55.")
    same = torch.tensor([[1.,1.,1.,1.],[0.,0.,0.,0.]])
    _check_close(_checked_advantages(advantages, same), torch.zeros_like(same),
                 "Если награды внутри каждой группы одинаковы, все преимущества равны нулю. Проверьте ось усреднения и добавку к знаменателю.")
    r = torch.tensor([[1.,0.,0.,0.],[0.,1.,1.,1.]], dtype=torch.float64)
    a = _checked_advantages(advantages, r)
    assert isinstance(a, torch.Tensor) and a.shape == r.shape and a.dtype == r.dtype and a.device == r.device, (
        "В advantages сохраните размер, тип данных и устройство исходного тензора наград.")
    _check_close(a.mean(1), torch.zeros(2,dtype=r.dtype), "Вычитайте среднюю награду отдельно для каждой строки.", atol=1e-8, rtol=0)
    _check_close(a[:,0], torch.tensor([3**.5,-3**.5],dtype=r.dtype),
                 "Проверьте нормировку преимуществ. Для дисперсии с делителем G в torch.std укажите correction=0. Добавьте 1e-6 к стандартному отклонению.",
                 atol=5e-6, rtol=0)
    print("Проверены награды и преимущества.")


def check_objective(token_terms, reduce_grpo):
    old = torch.full((2,3), -2., requires_grad=True)
    ratio = torch.tensor([[1.5,.5,1.],[.5,1.5,1.]])
    new = (old.detach()+ratio.log()).requires_grad_()
    ref = new.detach().clone().requires_grad_()
    adv = torch.tensor([1.,-1.], requires_grad=True)
    values, k = token_terms(new,old,ref,adv,0.04)
    _check_close(values, torch.tensor([[-1.2,-.5,-1.],[.8,1.5,1.]]),
                 "Проверьте знак потерь и отсечение в token_terms. Сравнивайте оба произведения уже после умножения на преимущество.")
    _check_close(k, torch.zeros_like(new), "При совпадении new и ref оценка KL равна нулю для каждого токена.")
    mask = torch.tensor([[1,1,0],[1,1,1]], dtype=torch.bool)
    loss = reduce_grpo(values, mask)
    _check_close(loss, torch.tensor(.125),
                 "Проверьте reduce_grpo. Сначала найдите среднее по двум и по трём действительным токенам, затем дайте обоим ответам одинаковый вес.")
    assert loss.requires_grad, "Сохраните связь потерь с new для обратного прохода."
    grads = torch.autograd.grad(loss,(new,old,ref,adv),allow_unused=True)
    assert all(g is None for g in grads[1:]), "Градиент должен проходить только через new. Проверьте detach() у old, ref и adv."
    _check_close(grads[0], torch.tensor([[0.,-.125,0.],[0.,.25,1./6]]),
                 "Проверьте градиент по new. Заполнители и токены, для которых минимум задаёт постоянная граница отсечения, имеют нулевой градиент.")

    x = torch.tensor([[-2.,-3.]])
    cost, kl = token_terms(x,x,x+math.log(2.),torch.tensor([0.]),0.1)
    _check_close(kl, torch.full_like(x,1.-math.log(2.)), "В оценке KL проверьте порядок вычитания логарифмов вероятностей и верните штраф до умножения на beta.")
    _check_close(cost, .1*kl, "При нулевом преимуществе вклад в потери равен штрафу KL, умноженному на переданный коэффициент beta.")
    # Для одного префикса перечислим все три возможных продолжения.
    p = torch.tensor([[.50], [.30], [.20]])
    q = torch.tensor([[.25], [.25], [.50]])
    _, k = token_terms(p.log(), p.log(), q.log(), torch.zeros(3), .04)
    exact = (p * (p.log() - q.log())).sum()
    estimate = (p * k).sum()
    _check_close(estimate, exact, "Усредните оценку KL по текущему распределению p. Проверьте знак ref − new.")
    print(f"Словарь из трёх токенов • KL по определению {exact:.6f} • среднее k с весами p {estimate:.6f}")
    print("Проверены отсечение, оценка KL, маска и градиенты.")


class StepStats:
    """Сводные показатели одного шага по всем токенам ответов."""
    def __init__(self, check_first):
        self.check_first = check_first
        self.totals = torch.zeros(3, device=device)

    @torch.no_grad()
    def record(self, new, prev, kl, valid):
        if self.check_first:
            same = torch.isclose(new, prev, rtol=1e-5, atol=1e-5)
            assert (same | ~valid).all(), "До первого обновления логарифмы вероятностей new и old должны совпадать."
        outside = ((new - prev).exp() - 1).abs() > EPS_CLIP
        self.totals += torch.stack([(kl * valid).sum(), (outside & valid).sum(), valid.sum()])

    def finish(self, norm):
        kl, outside, count = self.totals.tolist()
        assert count, "Передайте в stats.record данные каждого микробатча."
        assert math.isfinite(float(norm)), "Норма градиента должна быть конечной. Проверьте маски и масштаб потерь."
        return dict(kl=kl / count, outside=outside / count, norm=float(norm))


def check_step(trainer_cls):
    """Проверить оба метода на шести коротких ответах без вызова языковой модели."""
    trainer = trainer_cls.__new__(trainer_cls)
    trainer.first_update, trainer.beta = True, 0.07
    trainer.adapters = [torch.nn.Module(), torch.nn.Module()]
    for m in trainer.adapters:
        m.use_reference = False
    adv = torch.tensor([[1., -2., 1.], [-1., 3., -2.]])
    a = adv.to(device).flatten()
    valid = torch.arange(3, device=device) < torch.tensor([1, 3, 2, 1, 2, 1], device=device)[:, None]
    initial = -1 - torch.arange(18, device=device).reshape(6, 3).square() / 100
    p = torch.nn.Parameter(initial.clone())
    p.grad = torch.ones_like(p)  # Остаток от предыдущего шага.
    trainer.params = [p]
    trainer.optimizer = torch.optim.SGD(trainer.params, lr=1.)
    parts = [(slice(0, 2), 3), (slice(2, 3), 3), (slice(3, 5), 2), (slice(5, 6), 2)]
    batches = []
    for j, (s, width) in enumerate(parts):
        ids = torch.full((len(a[s]), width + 1), j, dtype=torch.long, device=device)
        batches.append((ids, torch.cat([torch.ones_like(ids[:, :1]), valid[s, :width].long()], 1), valid[s, :width]))

    grad = 2 * a[:, None] * valid / a.numel()
    norm = grad.norm()
    calls = []

    def action_logp(ids, attn, valid):
        j = int(ids[0, 0])
        s, w = parts[j]
        _check_close((ids, attn, valid), batches[j], "Передайте в self.action_logp три тензора микробатча.")
        if torch.is_grad_enabled():
            assert j == len(calls), "В каждом проходе обработайте все микробатчи по порядку, начиная с первого."
            if j:
                _check_close(p.grad, grad * trainer.scaler.factor * (torch.arange(6, device=device)[:, None] < s.start),
                             "Выполняйте backward() до следующего прямого прохода. Проверьте вес микробатча и масштаб потерь.")
            calls.append(j)
        flags = {m.use_reference for m in trainer.adapters}
        assert len(flags) == 1, "Переключите все адаптеры на одну модель."
        return p[s, :w] - 4 * flags.pop()

    trainer.action_logp = action_logp
    old, ref = trainer.logps(batches), trainer.logps(batches, reference=True)
    for result, offset in [(old, 0), (ref, 4)]:
        assert isinstance(result, list) and all(not x.requires_grad for x in result), (
            "Из logps верните список тензоров без градиентов.")
        _check_close(result, [initial[s, :w] - offset for s, w in parts],
                     "Проверьте порядок микробатчей и выбор модели в logps.")
    assert not any(m.use_reference for m in trainer.adapters), "После logps верните текущие параметры LoRA."

    fixed_old, fixed_ref = old, ref

    def token_terms(new, old, ref, adv, beta):
        j = calls[-1]
        s, _ = parts[j]
        _check_close((old, ref), (fixed_old[j], fixed_ref[j]), "Сопоставьте микробатч с его значениями old и ref.")
        _check_close(adv, a[s], "Учитывайте число ответов в каждом микробатче при выборе преимуществ.")
        assert beta == trainer.beta, "Передайте в self.token_terms коэффициент self.beta."
        return new * adv[:, None], -ref

    class Scaler:
        factor, updates, steps = 4., 0, 0

        def is_enabled(self):
            return True

        def scale(self, loss):
            return self.factor * loss

        def unscale_(self, optimizer):
            assert optimizer is trainer.optimizer and len(calls) == len(parts), (
                "Восстановите масштаб градиентов один раз после всех микробатчей.")
            _check_close(p.grad, self.factor * grad, "Проверьте накопление градиентов и долю ответов в микробатче.")
            p.grad.div_(self.factor)
            if not self.updates:
                p.grad[0, 0] = float("inf")  # В первом проходе имитируем переполнение FP16.

        def step(self, optimizer):
            assert self.updates == 1 and not self.steps, "При переполнении повторите проход до шага оптимизатора."
            _check_close(p.grad, grad / norm, "После unscale_ ограничьте норму всего градиента единицей.")
            optimizer.step()
            self.steps += 1

        def update(self):
            self.updates += 1
            self.factor /= 2
            calls.clear()

    trainer.scaler, trainer.token_terms = Scaler(), token_terms
    result = trainer.step(batches, old, ref, adv, lambda values, valid: 2 * (values * valid).sum() / len(values))
    assert trainer.scaler.steps == 1 and trainer.scaler.updates == 2, "После каждого прохода вызовите self.scaler.update()."
    assert not trainer.first_update, "После успешного шага установите self.first_update = False."
    _check_close(p, initial - grad / norm, "За один вызов step параметры должны обновиться ровно один раз.")
    expected = dict(kl=float((4 - initial)[valid].mean()), outside=0., norm=float(norm))
    _check_close(result, expected, "Верните результат stats.finish с нормой градиента до ограничения.", atol=1e-5, rtol=1e-5)
    print("Проверены текущая и опорная модели, накопление градиентов, повтор после переполнения и шаг оптимизатора.")


def check_round(grpo_round, advantages, reduce_grpo):
    questions = [{"target": 2}, {"target": 3}]
    texts = [["1 + 1"] + ["1 + 2"] * (G - 1) for _ in questions]
    expected = torch.tensor([[1.] + [0.] * (G - 1), [0.] + [1.] * (G - 1)])
    lengths = [3] * (len(questions) * G)
    batches_in_round, calls = object(), []

    def test_adv(rewards):
        calls.append("adv")
        _check_close(rewards, expected, "Передайте в adv_fn всю матрицу наград. Каждая строка соответствует своему вопросу.")
        return -advantages(rewards)

    def test_reduce(values, valid):
        return reduce_grpo(values, valid)

    class TestTrainer:
        def sample(self, rows):
            assert rows == questions and not calls, "В начале раунда вызовите sample один раз для всех вопросов."
            calls.append("sample")
            return texts, lengths, batches_in_round

        def logps(self, batches, reference=False):
            assert batches is batches_in_round, "В logps передайте batches целиком, как их вернул sample."
            assert "step" not in calls, "Вычислите old и ref до первого шага и сохраните их до конца раунда."
            calls.append("ref" if reference else "old")
            return -2 if reference else -1

        def step(self, batches, old, ref, adv, reduce_fn):
            assert batches is batches_in_round, "Передайте в step все микробатчи из sample в исходном порядке."
            assert (old, ref) == (-1, -2), "Проверьте порядок old и ref. Для опорной модели вызовите logps с reference=True."
            assert reduce_fn is test_reduce, "В step передайте функцию reduce_fn из аргументов grpo_round."
            _check_close(adv, -advantages(expected),
                         "Передайте в step результат adv_fn целиком. В этой проверке размер adv равен [2, 8]. Микробатчи обрабатывает сам step.")
            calls.append("step")
            return calls.count("step")

    answers, sizes, rewards, updates = grpo_round(questions, TestTrainer(), test_adv, test_reduce)
    assert sorted(calls[:4]) == ["adv","old","ref","sample"] and calls[4:] == ["step"] * INNER, (
        "Проверьте порядок вызовов. До двух шагов оптимизатора получите ответы, преимущества, old и ref по одному разу.")
    assert answers == texts and sizes == lengths, "Верните тексты и длины ответов без изменения порядка и группировки."
    assert updates == [1, 2], "В updates сохраните результаты обоих вызовов step в порядке выполнения."
    _check_close(rewards, expected, "Третьим результатом grpo_round должна быть матрица наград по вопросам и ответам.")
    print("Одна генерация, две оценки вероятностей и два шага оптимизатора.")


def check_normalization(dr_advantages, reduce_dr, reduce_grpo):
    for dtype in (torch.float32, torch.float64):
        r = torch.tensor([[1.,0.,0.,0.],[1.,1.,1.,1.]], dtype=dtype)
        a = _checked_advantages(dr_advantages, r)
        assert isinstance(a, torch.Tensor) and a.shape == r.shape and a.dtype == r.dtype and a.device == r.device, (
            "В dr_advantages сохраните размер, тип данных и устройство исходного тензора наград.")
        _check_close(a, r.new_tensor([[.75,-.25,-.25,-.25],[0.,0.,0.,0.]]),
                     "В Dr. GRPO вычтите среднюю награду каждой группы и сохраните исходный масштаб отклонений.")
    mask = torch.tensor([[1,1,0,0],[1,1,1,1]], dtype=torch.bool)
    x = torch.ones(2,4,requires_grad=True)
    dr = reduce_dr(x,mask)
    _check_close(dr, torch.tensor(6/(2*MAX_NEW)),
                 "В числителе учитывайте шесть действительных токенов. В знаменателе используйте M × lab.MAX_NEW независимо от длины ответов.")
    for fn in (reduce_grpo,reduce_dr):
        loss = fn(x,mask)
        assert loss.requires_grad, f"В {fn.__name__} сохраните связь потерь с values."
        g, = torch.autograd.grad(loss,x)
        assert not g[~mask].any(), f"В {fn.__name__} исключите заполнители из вычисления потерь."
        print(fn.__name__,"• отношение весов токена в коротком и длинном ответах",float(g[0,0]/g[1,0]))
    _check_close(g[mask], torch.full((6,),1/(2*MAX_NEW)), "В Dr. GRPO все действительные токены должны получить одинаковый вес.")
