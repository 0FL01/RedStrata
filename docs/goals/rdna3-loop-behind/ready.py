import json
import time
from urllib.request import urlopen

end = time.monotonic() + 90
while time.monotonic() < end:
    try:
        with urlopen('http://127.0.0.1:8080/health', timeout=2) as res:
            health = json.load(res)
        if health.get('loaded') and health.get('model') == 'inkling-2-mini':
            print('production ready: inkling-2-mini')
            break
    except (OSError, ValueError):
        pass
    time.sleep(.5)
else:
    raise SystemExit('service did not finish loading')
