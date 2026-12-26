"""Independent reference using the model author's local eager implementation."""
from settings import guard, MODEL, PROMPTS, tokenizer, tokens
import hashlib
import json
from pathlib import Path


def main():
    card = guard()
    import torch
    from transformers import AutoModelForCausalLM
    assert len(card) == 1 and torch.cuda.mem_get_info()[0] > 36 * 2**30
    for name, digest in {
        'modeling_deepseek.py': '7d8e5221095286eea991137760893fd7ba52727c0b4ebf48ec09e8bc56b45b9c',
        'configuration_deepseek.py': '6de5e7445ab490a16482027b131d5bd6a003da9b58a182a11432115fac84ce59',
        'config.json': 'f346286b0f1c8b044252fd54cb4fa78b9fab6472a6e8bebb9edfe03d414ea03d',
    }.items():
        if hashlib.sha256((MODEL / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unverified model code/config: {name}')
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=True, dtype=torch.bfloat16,
        attn_implementation="eager", use_safetensors=True).eval().cuda()
    tok = tokenizer()
    ref = []
    with torch.inference_mode():
        for prompt in PROMPTS:
            ids = tokens(tok, prompt)
            continuation, logits = [], []
            for step in range(4):
                inp = torch.tensor([ids + continuation], device='cuda')
                scores = model(input_ids=inp, use_cache=False).logits[0, -1].float().cpu()
                continuation.append(scores.argmax().item())
                logits.append(scores)
            ref.append(dict(prompt=prompt, ids=ids, continuation=continuation,
                            text=tok.decode(continuation), logits=torch.stack(logits)))
            print(prompt, continuation, ref[-1]["text"])
    torch.save(ref, 'results/oracle.pt')
    Path('results/oracle.json').write_text(json.dumps(dict(physical=card, samples=[
        {k:v for k,v in item.items() if k != "logits"} for item in ref
    ]), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
