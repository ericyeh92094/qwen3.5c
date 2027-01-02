"""Compares the engine with the official Hugging Face model, using the original weights.

Usage: python tests/compare_huggingface.py EXPORTED.bin HF_DIRECTORY
Needs torch and a transformers release that supports the model; about 9 GB of memory for a
2B model. The engine generates greedily from Q8 weights and the reference scores the same
tokens in float32, so logits differ by the quantization error. Conversations are compared
with the official chat template, token by token. Exits 1 if fewer than 95% of the engine's
choices are also the reference's first choice or any prompt tokenizes differently.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint, directory = (os.path.abspath(path) for path in sys.argv[1:])
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTEXT, NEW_TOKENS = 512, 48
PROMPTS = [
    'What is the capital of France? Answer in one sentence.',
    '請用兩句話介紹台北，並說明最佳旅遊季節。',
    'Write a Python function that returns the n-th Fibonacci number.',
    'Return only JSON with the keys "name" and "age" for a 30 year old person called Ann.',
    '把下面的句子翻成英文：「明天下午三點在會議室開會，請準時出席。」',
]
CALL = '{"type":"tool_call","name":"clock.now","arguments":{}}'
NATIVE_CALL = '<tool_call>\n<function=clock.now>\n</function>\n</tool_call>'
CONVERSATIONS = [
    [('user', 'Hi'), ('assistant', 'Hello!'), ('user', '現在幾點？')],
    [('system', 'Be brief.'), ('user', 'Hi'), ('assistant', 'Hello!'), ('user', 'Bye')],
    [('system', 'Use tools.'), ('user', '幾點了？'), ('assistant', CALL), ('tool', '{"ok":true}')],
    [('system', f'Call functions like this:\n{NATIVE_CALL}'), ('user', '幾點了？'),
     ('assistant', NATIVE_CALL), ('tool', '{"ok":true}')],
    [('system', 'Use tools.'), ('user', 'Hi'), ('assistant', 'Hello!'), ('user', 'Time?'),
     ('assistant', CALL), ('tool', '{"ok":false}'), ('assistant', CALL), ('tool', '{"ok":true}')],
]

tokenizer = AutoTokenizer.from_pretrained(directory)
model = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float32).eval()
vocab = model.get_output_embeddings().weight.shape[0]
same_tokens = matches = total = 0
kl_sum = 0.0

with tempfile.TemporaryDirectory() as work:
    flags = ['-O3', *os.environ.get('CFLAGS', '').split(), '-I.', '-D_FILE_OFFSET_BITS=64']
    subprocess.run(['cc', *flags, '-w', '-DREFERENCE_SOURCE="../runq.c"', 'tests/dump_logits.c',
                    '-o', f'{work}/dump', '-lm'], cwd=root, check=True)
    for prompt in PROMPTS:
        text = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        expected = tokenizer.encode(text, add_special_tokens=False)
        encoded = subprocess.run([f'{work}/dump', '--encode', checkpoint, str(vocab)],
                                 input=text.encode(), stdout=subprocess.PIPE, check=True).stdout
        same = np.frombuffer(encoded, np.int32).tolist() == expected
        same_tokens += same
        subprocess.run([f'{work}/dump', checkpoint, str(CONTEXT), text, str(NEW_TOKENS),
                        f'{work}/out'], check=True, stderr=subprocess.DEVNULL)
        steps = np.fromfile(f'{work}/out', np.dtype([('token', '<i4'), ('logits', '<f4', vocab)]))
        engine = torch.from_numpy(steps['logits'].copy())
        generated = steps['token'].tolist()
        with torch.no_grad():
            ids = torch.tensor([expected + generated[:-1]])
            reference = model(ids).logits[0, len(expected) - 1:].float()
        agree = int((reference.argmax(-1) == engine.argmax(-1)).sum())
        p, q = reference.log_softmax(-1), engine.log_softmax(-1)
        kl = (p.exp() * (p - q)).sum(-1)
        kl_sum += float(kl.sum())
        matches += agree
        total += len(generated)
        print(f'{agree}/{len(generated)} first choices agree, mean KL {float(kl.mean()):.4f}, '
              f'max |logit difference| {float((reference - engine).abs().max()):.2f}, '
              f'prompt tokens {"identical" if same else "DIFFERENT"}: {prompt[:40]!r}')

    subprocess.run(['cc', *flags, '-w', '-DRUNQ_LIBRARY', 'tests/dump_chat.c',
                    '-o', f'{work}/chat', '-lm'], cwd=root, check=True)
    for conversation in CONVERSATIONS:
        expected = tokenizer.encode(tokenizer.apply_chat_template(
            [{'role': role, 'content': content} for role, content in conversation],
            tokenize=False, add_generation_prompt=True, enable_thinking=False),
            add_special_tokens=False)
        encoded = subprocess.run([f'{work}/chat', checkpoint, *sum(conversation, ())],
                                 stdout=subprocess.PIPE, check=True).stdout
        same = np.frombuffer(encoded, np.int32).tolist() == expected
        same_tokens += same
        print(f'conversation {"-".join(role for role, _ in conversation)}: '
              f'{len(expected)} tokens {"identical" if same else "DIFFERENT"}')

print(f'total: {matches}/{total} first choices agree, mean KL {kl_sum / total:.4f}, '
      f'{same_tokens}/{len(PROMPTS) + len(CONVERSATIONS)} prompts tokenized identically')
sys.exit(0 if matches >= 0.95 * total and same_tokens == len(PROMPTS) + len(CONVERSATIONS) else 1)
