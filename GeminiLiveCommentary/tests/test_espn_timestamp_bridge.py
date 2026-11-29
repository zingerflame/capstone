import copy
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from espn_timestamp_bridge import aligned_time,context_at_time,build_final_prompt,moments_from_examples,run


def play(id,clock,home,away,text,wall=None,period=1):
    return {'id':id,'period':period,'period_label':f'Q{period}','clock':clock,'type':'Shot',
        'team':'Home','players':['ESPN Player'],'text':text,'scoring':True,
        'home_score':home,'away_score':away,'wallclock':wall}


def snapshot():
    return {'kind':'team','sport':'basketball','sport_key':'nba','event_id':'123',
        'teams':{'home':{'name':'Home','abbr':'H','score':999},'away':{'name':'Away','abbr':'A','score':888}},
        'status':{'state':'post','description':'Final','detail':'FUTURE_FINAL'},'game':{'league':'NBA'},
        'team_stats':{'secret':'FUTURE_STATS'},'recap':'FUTURE_RECAP','key_events':[],
        'plays':[play('p1','11:30',2,0,'FIRST_PLAY','2026-01-01T00:00:10Z'),
                 play('p2','10:00',2,3,'SECOND_PLAY','2026-01-01T00:01:00Z'),
                 play('p3','09:00',4,3,'FUTURE_PLAY','2026-01-01T00:02:00Z')]}


def test_video_time_requires_alignment_and_timezone():
    m={'id':'a','video_id':'V010','timestamp_seconds':12.5}
    a={'video_id':'V010','continuous_spans':[{'video_start_seconds':10,'video_end_seconds':20,'wallclock_start':'2026-01-01T00:00:00Z'}]}
    assert aligned_time(m,a)[0]=='2026-01-01T00:00:02.500000+00:00'
    with pytest.raises(ValueError):aligned_time({**m,'timestamp_seconds':20},a)
    with pytest.raises(ValueError):aligned_time({**m,'video_id':'different'},a)
    a['continuous_spans'][0]['wallclock_start']='2026-01-01T00:00:00'
    with pytest.raises(ValueError):aligned_time(m,a)


def test_game_clock_filters_future_and_final_stats_even_if_feed_unsorted():
    s=snapshot();s['plays']=[s['plays'][2],s['plays'][0],s['plays'][1]]
    c=context_at_time(s,{},'nba','Q1 10:30')
    assert [p['id'] for p in c['plays']]==['p1'] and c['score']==[2,0]
    prompt=build_final_prompt(c,{'id':'a','video_id':'V010','timestamp_seconds':1},'')
    assert all(secret not in prompt for secret in ['FUTURE_PLAY','FUTURE_STATS','FUTURE_RECAP','999','888'])


def test_wallclock_drops_untimed_events_and_never_overrides_score_from_snapshot():
    s=snapshot();s['plays'].append(play('unknown','08:00',99,99,'UNTIMED_FUTURE'))
    c=context_at_time(s,{},'nba','2026-01-01T00:01:00Z')
    assert c['score']==[2,3] and len(c['plays'])==2
    c=context_at_time(snapshot(),{},'nba','Q1 0:00')
    assert c['score']==[4,3]  # not final snapshot 999-888


def test_soccer_stoppage_time_and_later_period_are_distinct():
    s=snapshot();s['sport']='soccer'
    s['plays']=[play('p1',"45'+1'",0,0,'first',period=1),play('p2',"45'+3'",1,0,'later',period=1),play('p3',"46'",1,0,'second half',period=2)]
    c=context_at_time(s,{},'epl','45+2')
    assert [p['id'] for p in c['plays']]==['p1']


def test_no_tennis_pbp_does_not_fabricate_historical_score():
    assert context_at_time({'kind':'tennis'}, {},'atp','Q1 10:00')['status']=='unsupported'
    s=snapshot();s['plays']=[]
    assert context_at_time(s,{},'nba','Q1 10:00')['status']=='unavailable'


def test_selector_adapter_never_imports_target_labels():
    rows=[{'id':'a','video_id':'V010','split':'test','center_seconds':10.,
        'frames':[{'timestamp':9.9,'source_frame':99},{'timestamp':10.1,'source_frame':101}],
        'output':{'name':'SECRET_TRUTH'},'original_annotation':{'secret':'SECRET_ANNOTATION'}}]
    out=moments_from_examples(rows)
    assert 'SECRET' not in json.dumps(out)
    assert out[0]['timestamp_seconds']==10 and out[0]['source_frame']==99


def test_chain_passes_espn_to_llm_and_resumes_without_duplicate_calls(tmp_path):
    moments=[{'id':'a','video_id':'V010','timestamp_seconds':10.},
             {'id':'b','video_id':'V010','timestamp_seconds':11.},
             {'id':'c','video_id':'V010','timestamp_seconds':12.}]
    alignment={'video_id':'V010','sport':'nba','event_id':'123',
        'by_sequence_id':{'a':'Q1 10:30','b':'Q1 10:30','c':'Q1 09:30'}}
    calls=[]
    def generate(prompt):
        calls.append(prompt);return {'text':f'Comment {len(calls)}.'}
    result=run(moments,alignment,snapshot(),{},tmp_path,generate,'test-model')
    assert [r['status'] for r in result]==['generated','duplicate_espn_plays','generated']
    assert 'FIRST_PLAY' in calls[0] and 'SECOND_PLAY' in calls[1] and 'FUTURE_PLAY' not in ''.join(calls)
    assert 'Comment 1.' in calls[1]
    run(moments,alignment,snapshot(),{},tmp_path,generate,'test-model')
    assert len(calls)==2
    with pytest.raises(ValueError):run(moments,{**alignment,'event_id':'WRONG'},snapshot(),{},tmp_path)


def test_prepare_only_makes_no_llm_calls(tmp_path):
    m=[{'id':'a','video_id':'V010','timestamp_seconds':10.}]
    a={'video_id':'V010','sport':'nba','event_id':'123','by_sequence_id':{'a':'Q1 10:30'}}
    result=run(m,a,snapshot(),{},tmp_path)
    assert result[0]['status']=='prepared' and not (tmp_path/'calls').exists()
