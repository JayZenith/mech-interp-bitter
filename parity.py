import json
import torch
from live import target_model
from paper import generate
from screen import ROOT,TRANSFER

if __name__=="__main__":
    torch.set_num_threads(4)
    model=target_model()
    src=("transfer-ledger-test" if TRANSFER else "ledger-dev")+".jsonl"
    case=json.loads((ROOT/src).read_text().splitlines()[0])["cases"][1]
    ids=torch.tensor([case["input_ids"]])
    with torch.inference_mode():
        custom,selected=generate(model,ids,len(case["output_ids"]))
        baseline=model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=len(selected),do_sample=False,use_cache=True,output_logits=True,return_dict_in_generate=True,pad_token_id=model.config.eos_token_id)
    ordinary=torch.cat(baseline.logits)
    assert selected==baseline.sequences[0,len(ids[0]):].tolist()
    error=float((ordinary-custom).abs().max())
    torch.testing.assert_close(custom,ordinary,rtol=2e-5,atol=2e-5)
    (ROOT/(("transfer-" if TRANSFER else "")+"generation-parity.json")).write_text(json.dumps(dict(max_logit_error=error,matched_ids=selected)))
