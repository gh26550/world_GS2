"""Persistent image-request process; one request at a time, no prefetch."""
import asyncio,importlib.util,json,sys,traceback
from pathlib import Path
spec=importlib.util.spec_from_file_location('worldgs_image_worker',sys.argv[1])
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
async def main():
    for line in sys.stdin:
        job=json.loads(line);done=Path(job['done'])
        try:
            request=json.loads(Path(job['request']).read_text())
            await worker.run(request)
            result={'success':True}
        except Exception as error:
            traceback.print_exc();result={'success':False,'error':str(error)}
        tmp=done.with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(done)
asyncio.run(main())
