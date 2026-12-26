"""Independent full-context CPU reference using PyTorch scaled dot-product attention."""
import argparse
import json
from pathlib import Path

import numpy as np

from .generation import generate, generate_cached
from .model import ModelConfig, NumpyDecoder, initialize, normalize_ids, weight_digest


class SDPAReference:
    """Same mathematical model and weights, independent attention primitive."""

    def __init__(self, config, weights):
        import torch
        self.config=config
        self.w={k:torch.tensor(v,dtype=torch.float32) for k,v in weights.items()}

    def logits(self, token_ids):
        import torch
        from torch.nn import functional as F
        c=self.config
        ids=torch.as_tensor(normalize_ids(token_ids,c),dtype=torch.long)
        b,t=ids.shape
        h,n=c.hidden_size,c.heads
        w=self.w
        with torch.inference_mode():
            x=F.embedding(ids,w["token"])+w["position"][:t]
            for i in range(c.layers):
                def norm(z,name):
                    return F.layer_norm(z,(h,),w[f"{i}_{name}_scale"],w[f"{i}_{name}_bias"],1e-5)
                a=norm(x,"attention")
                projected=F.linear(a,w[f"{i}_qkv"].T)
                q,k,v=[z.reshape(b,t,n,h//n).permute(0,2,1,3) for z in projected.split(h,dim=-1)]
                attended=F.scaled_dot_product_attention(q,k,v,dropout_p=0.0,is_causal=True)
                x=x+F.linear(attended.permute(0,2,1,3).reshape(b,t,h),w[f"{i}_attention_out"].T)
                x=x+F.linear(F.gelu(F.linear(norm(x,"mlp"),w[f"{i}_mlp_in"].T),
                                     approximate="tanh"),w[f"{i}_mlp_out"].T)
            return F.linear(F.layer_norm(x,(h,),w["final_scale"],w["final_bias"],1e-5),w["lm_head"].T).numpy()

    def next_token(self, ids):
        return int(self.logits([ids])[0,-1].argmax())


def run(seed=42):
    import torch
    from .torch_model import TorchDecoder
    torch.set_num_threads(1)
    cfg=ModelConfig();weights=initialize(cfg,seed)
    ref=SDPAReference(cfg,weights)
    models={"numpy":NumpyDecoder(cfg,weights),"torch":TorchDecoder(cfg,weights)}
    rng=np.random.default_rng(seed+1)
    cases=[];max_errors={k:0.0 for k in models}
    for batch in (1,3):
        for length in (1,8,32,96):
            ids=rng.integers(0,cfg.vocab_size,(batch,length)).tolist()
            expected=ref.logits(ids)
            errors={}
            for name,m in models.items():
                actual=m.logits(ids)
                np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=3e-6)
                errors[name]=float(np.max(np.abs(actual-expected)))
                max_errors[name]=max(max_errors[name],errors[name])
            cases.append({"batch":batch,"length":length,"max_abs_error":errors})
    greedy=[]
    for length in (8,32,64):
        prompt=rng.integers(0,cfg.vocab_size,length).tolist()
        expected=generate(ref,prompt,8).tokens
        for m in models.values():
            if generate_cached(m,prompt,8).tokens!=expected:
                raise RuntimeError("cached output differs from SDPA reference")
        greedy.append({"prompt":prompt,"tokens":expected})
    return {"schema_version":1,"reference":"torch.nn.functional.scaled_dot_product_attention",
            "torch_version":torch.__version__,"weights_sha256":weight_digest(weights),
            "max_abs_error":max_errors,"rtol":1e-4,"atol":3e-6,"logit_cases":cases,"greedy_cases":greedy}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    r=run(a.seed)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+"\n")
    print("SDPA reference matched both decoders:",r["max_abs_error"])


if __name__=="__main__":
    main()
