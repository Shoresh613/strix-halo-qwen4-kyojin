#!/usr/bin/env python3
"""Capture what tools/qwen/draft2s_pack.py needs: the MTP draft head's real inputs, and the decoded output head (W.npy).

Run from the patched Kyojin checkout, in its Python environment:  capture_draft_inputs.py MODEL_DIR OUT_DIR
Needs the GPU. Took about four minutes here: 32 prompts, up to 640 tokens each, four at a time. Every fourth group is
marked "test" and is not used when the head is built. Two of the prompts contain parts of Kyojin's own source.
"""
import os,sys,time,json
os.environ.update(EXL3_DENSE_K8='1',EXL3_GEMV_R_WIDE8='0',EXL3_WARM_DENSE='0',EXL3_WARM_PREFILL='0',EXL3_DRAFT2S='')
sys.path[:0]=['tools/qwen','.']
import torch,numpy as np,serve
MODEL,OUT=sys.argv[1:3]; NT,LIM=640,32; os.makedirs(OUT,exist_ok=True)
eng=serve.QwenEngine(MODEL,65536,sessions=4,vision=False,cache_bits=8); eng.warmup()
lm=eng.model.modules[eng.model.logit_layer_idx]; V=eng.model.config.vocab_size
print('HEAD',type(lm.inner).__name__,'K',lm.inner.K,'mul1',getattr(lm.inner,'mul1',None),'mcg',getattr(lm.inner,'mcg',None),lm.inner.in_features,lm.inner.out_features,'V',V,lm.pre_scale,lm.softcap,lm.post_scale,flush=True)
W=lm.inner.get_weight_tensor().float().cpu().numpy(); assert W.shape==(lm.inner.in_features,lm.inner.out_features); np.save(f'{OUT}/W.npy',W.astype(np.float32)); del W
mix=eng.draft_model.stack_out.mixer; f=mix.forward; buf=[]
def fw(x,*a,**k):
    r=f(x,*a,**k); buf.append(r.detach().reshape(-1,r.shape[-1]).half().clone()); return r
mix.forward=fw
src=open('tools/qwen/serve.py').read(); pol=open('exllamav3/modules/attn.py').read()
U=['Förklara på svenska hur TCP hanterar paketförlust, med exempel.','Skriv ett utkast till ett personligt brev för en tjänst som systemutvecklare. Var konkret och saklig.',
'Implement a concurrent rate limiter in Go with tests.','Write a React component in TypeScript for a sortable, filterable table, with tests.',
'Return a JSON array of 20 tool calls with name (bash, read, edit, grep), arguments and id for debugging a failing Python test suite.',
'Summarise this code and list possible bugs:\n```python\n'+src[20000:32000]+'\n```','Refactor this code into smaller functions and return the full result:\n```python\n'+pol[3000:9000]+'\n```',
'Vad är skillnaden mellan en process och en tråd? Jämför för- och nackdelar i en tabell.','Write a short story about a lighthouse keeper who finds a letter.',
'Skriv ett bash-skript som säkerhetskopierar en mapp, roterar gamla kopior och loggar fel.','Design a PostgreSQL schema for a booking system and explain every index. Include SQL.',
'Plan a step by step migration from a monolith to services. Discuss risks.','Skriv en dagbokstext från en vandring i Sarek, cirka 500 ord.',
'Solve: a tank fills in 6 hours with pipe A and 9 hours with pipe B, and drains in 18 hours with pipe C. All open. How long? Show every step.',
'Write a Rust parser for a small arithmetic language with error messages.','Ge en strukturerad genomgång av hur lithiumbatterier åldras.',
'Create a docker-compose file for a web app with a database, cache and reverse proxy, and explain it.','Write unit tests for this code:\n```python\n'+src[60000:68000]+'\n```',
'Skriv en rapport om fördelar och risker med att köra språkmodeller lokalt.','Explain how garbage collection works in the JVM for an experienced C programmer.',
'Generate a markdown changelog and a release email for a fictional CLI tool, version 4.2.','Översätt till engelska och förklara grammatiken: "Hade jag vetat det tidigare hade vi kunnat åka redan i går."',
'Write a CSS and HTML landing page for a bakery, without frameworks.','Analysera orsakerna till att ett nattligt jobb ibland tar tre gånger så lång tid. Ge en felsökningsplan.',
'Write a C implementation of a hash map with open addressing.','Skriv SQL-frågor för månadsvis omsättning, kundbortfall och topp tio produkter, med förklaringar.',
'Give a unified diff that adds retry logic to this file:\n```python\n'+src[100000:106000]+'\n```','Explain Bayes theorem with three worked examples.',
'Skriv ett mejl till en hyresvärd om ett fuktproblem, och ett svar från hyresvärden.','Write a Python asyncio web crawler with politeness limits and tests.',
'Compare Kubernetes, Nomad and plain systemd for a small team.','Beskriv hur man felsöker en långsam Linuxdator, med kommandon och tolkning av utdata.']
P=lambda s,t:f"<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n"+('' if t else '\n</think>\n\n')
rec=[];t0=time.time()
for b in range(0,min(LIM,len(U)),4):           # four at a time
    g=eng.generator
    for j,u in enumerate(U[b:b+4]):
        g.enqueue(eng.Job(input_ids=eng.tokenizer.encode(P(u,(b//4+j)%2),add_bos=False,encode_special_tokens=True),max_new_tokens=NT,sampler=eng._sampler({'temperature':0.0}),stop_conditions=eng.eos))
    buf.clear(); tk=0
    while g.num_remaining_jobs():
        for r in g.iterate():
            if r.get('token_ids') is not None: tk+=int(r['token_ids'].numel())
    h=torch.cat(buf).cpu().numpy(); ok=np.isfinite(h).all(1)&(np.abs(h).sum(1)>0); h=h[ok]
    i=len(rec); np.save(f'{OUT}/h_{i}.npy',h); rec.append({'split':'test' if b//4%4==3 else 'train','rows':len(h)})
    print(i,rec[-1],'dropped',int((~ok).sum()),'tokens',tk,round(time.time()-t0),'s',flush=True)
json.dump({'head':{'vocab':V},'rec':rec},open(f'{OUT}/rec.json','w')); print('DONE',{s:sum(r['rows'] for r in rec if r['split']==s) for s in ('train','test')})
