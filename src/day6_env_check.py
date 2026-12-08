import time
print('DAY6 ENV CHECK',flush=True)
for name in ('numpy','scipy','pandas','sklearn','config','metadata','classification_pipeline'):
 print(f'{name}: START',flush=True); t=time.perf_counter()
 try:
  __import__(name); print(f'{name}: PASS seconds={time.perf_counter()-t:.3f}',flush=True)
 except Exception as e:
  print(f'{name}: FAIL {e!r}',flush=True); raise
print('FINAL: PASS',flush=True)
