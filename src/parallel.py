import contextvars
from concurrent.futures import ThreadPoolExecutor


# Like map(), but in parallel. The results keep the order of the inputs.
# Each task runs in its own copy of the context, so Langfuse traces stay attached to the parent
# trace.
def pmap(function, items, workers=1):
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [function(item) for item in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(contextvars.copy_context().run, function, item) for item in items]
        return [future.result() for future in futures]
