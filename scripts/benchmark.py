import argparse
import json
import os
import time
import httpx
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:8000');p.add_argument('--n',type=int,default=50);a=p.parse_args()
latencies=[]
with httpx.Client(base_url=a.url,headers={'X-API-Key':os.environ['API_KEY']},timeout=120) as client:
    for i in range(a.n+5):
        start=time.perf_counter();r=client.post('/v1/predict',json={'text':'A neutral example for a benchmark.','language':'en'});r.raise_for_status()
        if i>=5: latencies.append((time.perf_counter()-start)*1000)
print(json.dumps({'requests':a.n,'p50_ms':float(np.percentile(latencies,50)),
                  'p95_ms':float(np.percentile(latencies,95)),'sequential_rps':1000/float(np.mean(latencies)),
                  'model':r.json()['model_version'],'note':'Sequential localhost workload; not concurrent capacity.'},indent=2))
