import re
import math
def regular(points):
    a,b = points
    return (a in ('0','15','30','40') and b in ('0','15','30','40')) or sorted(points)==['40','AD']


def checked(rows):
    if not isinstance(rows,list) or len(rows)!=2:
        raise ValueError('expected two players')
    for r in rows:
        if not isinstance(r,dict) or not isinstance(r.get('player'),str) or not r['player'].strip() or r['player'].casefold()=='unknown':
            raise ValueError('missing player')
        if any(type(r.get(k)) is not int or r[k]<0 for k in ('sets','games')):
            raise ValueError('invalid set or game count')
    if rows[0]['player'].casefold()==rows[1]['player'].casefold():
        raise ValueError('duplicate player')
    if max(r['sets'] for r in rows)>3:
        raise ValueError('invalid set count')
    games=sorted(r['games'] for r in rows)
    if games[1]>7 and games[1]-games[0]>2:
        raise ValueError('invalid extended-set games')
    if games[1]>=6 and games[1]-games[0]>=2 and any(r.get('points')!='0' for r in rows):
        raise ValueError('points displayed in a completed set')
    points=[r.get('points') for r in rows]
    if any(not isinstance(p,str) for p in points):
        raise ValueError('missing points')
    if not regular(points) and not (all(r['games']==6 for r in rows) and all(re.fullmatch(r'\d+',p) for p in points)):
        raise ValueError('invalid point score')
    return sorted(rows,key=lambda r:r['player'].casefold())


def transition(old,new):
    if [r['player'].casefold() for r in old]!=[r['player'].casefold() for r in new]:
        raise ValueError('different players')
    for key in ('sets','games'):
        if any(b[key]<a[key] for a,b in zip(old,new)):
            raise ValueError(f'{key} regressed')
        if any(b[key]>a[key] for a,b in zip(old,new)):
            return
    a,b=([r['points'] for r in board] for board in (old,new))
    if all(r['games']==6 for r in new) and all(p.isdigit() for p in a+b):
        if any(int(y)<int(x) for x,y in zip(a,b)):
            raise ValueError('tiebreak regressed')
    else:
        order=['0','15','30','40','AD']
        if any(order.index(y)<min(3,order.index(x)) for x,y in zip(a,b)):
            raise ValueError('points regressed')


def call(rows,old):
    a,b=rows
    prior={r['player']:r for r in old or []}
    clauses=[]
    for key,noun in [('sets','sets'),('games','games')]:
        if old and all(prior.get(r['player'],{}).get(key)==r[key] for r in rows):
            continue
        x,y=a[key],b[key]
        if key=='sets' and x==y==0:
            continue
        if x==y:
            clauses.append(f'{noun} level at {x} apiece')
        else:
            leader=a if x>y else b
            clauses.append(f"{leader['player']} leads {max(x,y)}-{min(x,y)} in {noun}")
    x,y=a['points'],b['points']
    if 'AD' in (x,y):
        clauses.append('advantage '+(a if x=='AD' else b)['player'])
    elif x==y:
        clauses.append('deuce' if x=='40' else ('love all' if x=='0' else f'{x} all'))
    else:
        high,low=sorted(rows,key=lambda r:int(r['points']),reverse=True)
        clauses.append(f"{high['points']}-{low['points'] if low['points']!='0' else 'love'} to {high['player']}")
    sentence=', '.join(clauses)
    return sentence[0].upper()+sentence[1:]+'.'


def changed_call(report, old, new, event):
    # Attribute a point only if the outcome and a one-point scoreboard step agree.
    before, after = checked(old), checked(new)
    if all((a['sets'], a['games']) == (b['sets'], b['games']) for a,b in zip(before,after)):
        steps = {('0','15'), ('15','30'), ('30','40'), ('40','AD')}
        for i, player in enumerate(after):
            other = 1-i
            advanced = (before[i]['points'],player['points']) in steps
            if advanced and before[other]['points']==after[other]['points']:
                actor = (event.get('name') or '').casefold()
                outcome = (event.get('consequence') or '').strip().casefold()
                if outcome in ('ace','winner') and actor == player['player'].casefold():
                    return f"That {outcome} moves the score to {report[:1].lower()+report[1:]}"
                if outcome == 'double fault' and actor == after[other]['player'].casefold():
                    return "The double fault makes it "+report[:1].lower()+report[1:]

    if ' leads ' in report.split(',')[0]:
        return report.replace(' leads ', ' now leads ', 1)
    if report.startswith(('Games level', 'Sets level')):
        return report.replace(' level', ' are now level', 1)
    if report.startswith('Advantage '):
        return "It's now advantage "+report[len('Advantage '):]
    if report == 'Deuce.':
        return "The game is level now at deuce."
    return "It's now "+report[:1].lower()+report[1:]


def clean_commentary(text):
    location = r"at the (?:near|far) end"
    text = re.sub(r" is " + location + r", hitting", " hits", text)
    text = re.sub(r", who is positioned " + location + r"(?=[.!?])", "", text)
    text = re.sub(r", " + location + r", ", " ", text)
    return re.sub(r" " + location + r"\b", "", text)
