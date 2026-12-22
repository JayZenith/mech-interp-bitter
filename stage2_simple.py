"""Native-chat base sanity check with balanced option order and robust grading."""
import json,re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from stage1 import STAGE
from stage1_qwen import QWEN
from stage2_corpus import OUT
from offline_papers import write_json

def answer(text):
    value=text.strip()
    for pattern in [r"\**([A-D])\**[.)]?",r"(?:the )?(?:correct )?answer(?: is|:| =)+\s*\**([A-D])\**[.)]?",r'\{"answer"\s*:\s*"([A-D])"\}']:
        m=re.fullmatch(pattern,value,re.I)
        if m:return m[1].upper()
    # Accept explicit option markers with explanation, but never infer a letter
    # from an incidental mention in a calculation.
    marks=re.findall(r"(?:^|\n|(?:correct )?answer is:?\s*|answer:\s*)\**([A-D])[.)](?=\s)",value,re.M|re.I)
    unique={k.upper() for k in marks}
    if len(unique)==1:return unique.pop()
    return None

def main():
    torch.set_num_threads(4)
    rev=(STAGE/"qwen3.revision").read_text().strip()
    tok=AutoTokenizer.from_pretrained(QWEN,revision=rev,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(QWEN,revision=rev,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval()
    for text,y in [("B","B"),("Answer: **C**","C"),('{"answer":"D"}',"D"),("A or D",None),("address 4",None)]:
        assert answer(text)==y
    problems=[
      ("Find the exact address [19, outputs, 0].",["[19, outputs, 1]","[19, outputs, 0]","[20, outputs, 0]","[19, args, 0]"],1),
      ("A dependency tool reported activation node 8 and weight node 4. Which is the activation node?",["8","4","0","5"],0),
      ("A weight is 3 and the activation is 2. Their product is the output. What is the absolute change if activation becomes zero?",["2","3","5","6"],3),
      ("The original logit is 1.0 and the edited logit is 0.75. What is the absolute change?",["1.75","0","0.25","0.75"],2),
      ("Which read gets values 16 through 23 inclusive?",["start 16 count 7","start 15 count 8","start 16 count 8","start 23 count 8"],2)]
    rows=[]
    for i,(question,choices,idx) in enumerate(problems):
        for shift in range(4):
            labels="ABCD"
            choices2=choices[shift:]+choices[:shift]
            prompt=question+"\n"+"\n".join(k+". "+v for k,v in zip(labels,choices2))+"\nReply with exactly one answer letter."
            ids=tok.apply_chat_template([dict(role="user",content=prompt)],add_generation_prompt=True,enable_thinking=False,return_tensors="pt")
            out=model.generate(ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=96,pad_token_id=tok.eos_token_id)
            raw=tok.decode(out[0,ids.shape[1]:],skip_special_tokens=True)
            rows.append(dict(problem=i,shift=shift,expected=labels[(idx-shift)%4],answer=answer(raw),raw=raw))
    write_json(OUT/"grader-native-chat.json",dict(rows=rows,correct=sum(r["expected"]==r["answer"] for r in rows),parseable=sum(r["answer"] is not None for r in rows)))
if __name__=="__main__":
    with torch.inference_mode():main()
