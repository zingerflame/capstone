from copy import deepcopy
import pytest
from sports_events.player_boxes import match_context, frame_boxes


def test_match_context_requires_right_match_and_anchor():
    spec = dict(players=['First Player','Second Player'], league='wta', date='20120803', espn_code='123')
    timeline = dict(players=list(reversed(spec['players'])), event_id='99', espn_code='123',
                    source='https://site.api.espn.com/apis/site/v2/sports/tennis/wta/scoreboard?dates=20120803&limit=1000',
                    updates=[[30, 'Set 1 finished 6-3 in that player order.']])
    assert '6-3' not in match_context(timeline, spec, 29.99)
    assert 'Second Player faces First Player. Set 1 finished 6-3' in match_context(timeline, spec, 30)
    for bad in [dict(players=['First Player','Other']),dict(espn_code='321'),dict(source='other')]:
        with pytest.raises(ValueError):
            match_context({**timeline, **bad}, spec, 30)
    unordered = deepcopy(timeline)
    unordered['updates'].append([1,'Earlier'])
    with pytest.raises(ValueError):
        match_context(unordered, spec, 30)


def test_retrieves_only_person_ids_and_rescales_boxes():
    person = {'kind':'person','track_id':'track_00007','bbox':[20,10,80,90]}
    frame = dict(width=200,height=100,objects=[person,{**person,'kind':'tennis_racket'},
                                              {**person,'track_id':None}])
    assert frame_boxes(frame) == [{'box_id':'track_00007','xyxy':[.1,.1,.4,.9]}]
