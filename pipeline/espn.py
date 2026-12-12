import asyncio
import json
from urllib.request import urlopen
from sports_events.espn_tennis import prepare, context_at, match_plays
from .constants import Context

class ESPNModule:
    def __init__(self, spec):
        self.spec = spec
        self.cache = {}
        self.pending = set()
        self.errors = {}

    def poll(self, timestamp):
        spec = self.spec
        url = ("https://site.api.espn.com/apis/site/v2/sports/tennis/"
               f"{spec['league']}/scoreboard?dates={spec['date']}&limit=1000")
        with urlopen(url, timeout=8) as response:
            board = json.load(response)
        match = prepare(spec,board,match_plays(spec,board,None))
        return Context(timestamp=timestamp,text=context_at(match,timestamp))

    async def _store(self, t):
        try:
            item = await asyncio.to_thread(self.poll,t)
            if item.timestamp <= t:
                self.cache[item.timestamp] = item
        except Exception as exc:
            self.errors[t] = str(exc)

    async def lookup(self,t):
        task = asyncio.create_task(self._store(t))
        self.pending.add(task)
        task.add_done_callback(self.pending.discard)
        await asyncio.wait({task},timeout=1.0)
        latest = max((k for k in self.cache if k<=t),default=None)
        return self.cache.get(latest)
