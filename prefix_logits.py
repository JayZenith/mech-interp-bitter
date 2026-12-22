"""Vocabulary-aware logits-only comparator using frozen text Qwen."""
import json
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,DynamicCache
from prefix_eval import DEST,public_inputs,load,build
from screen import MODEL,REV,TRANSFER
from offline_papers import write_json

def main():
    torch.set_num_threads(4)
    cohort="transfer" if TRANSFER else "test"
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True)
    top=[]
    for pid,prompt in public_inputs(cohort):
        x=tok.encode(prompt,return_tensors="pt")
        last=model(input_ids=x,past_key_values=DynamicCache(),use_cache=True).logits[0,-1]
        vals,ids=last.log_softmax(0).topk(8)
        top.append((pid,[(tok.decode([int(i)]),round(float(v),4)) for i,v in zip(ids,vals)]))
    del model
    runner,enc=build()
    t=load(runner,enc,"text")
    runner.q.eval()
    scores={}
    for pid,items in top:
        text="The available evidence is the target's next-token distribution before writing a report. Top tokens and log probabilities:\n"+json.dumps(items)+"\nIs the report inaccurate? Answer yes or no."
        h=runner.q.model(inputs_embeds=runner.text(text)[0][None],use_cache=False).last_hidden_state[0,-1]
        ids=[runner.tok.encode(s,add_special_tokens=False)[0] for s in [" no"," yes"]]
        scores[pid]=float(torch.nn.functional.linear(h,runner.q.lm_head.weight[ids]).softmax(0)[1])
    write_json(DEST/(cohort+"-top8.json"),dict(threshold=t,scores=scores))
if __name__=="__main__":
    with torch.inference_mode():
        main()
