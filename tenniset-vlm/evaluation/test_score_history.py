import unittest
from score_history import ScoreHistory

def board(a='15', b='0', games=(1,0), sets=(0,0)):
    return [dict(player=name,sets=s,games=g,points=p) for name,s,g,p in
            zip(('Williams','Sharapova'),sets,games,(a,b))]

def observe(state,score,report=None):
    event=dict(name='Williams',box_id=None,action_base='hit',action_details='forehand',consequence=None)
    return state.apply(dict(event=event,score=score,play_by_play='Williams rolls the forehand.',score_report=report),len(state.lines))

class TestHistory(unittest.TestCase):
    def test_state_and_announcements(self):
        state=ScoreHistory()
        first=observe(state,board())
        self.assertIn('15-love to Williams',first['commentary'])
        self.assertIsNone(observe(state,board()[::-1],'deuce')['score_report'])
        self.assertIsNone(observe(state,None)['score_report'])
        self.assertEqual('rejected',observe(state,board('0','0'))['score_check']['status'])
        self.assertEqual(state.last,board())
        change=observe(state,board('30','0'))
        self.assertIn('30-love to Williams',change['commentary'])
        self.assertEqual(len(state.changes),1)

    def test_changes_and_resets(self):
        state=ScoreHistory()
        for score in (board('40','40'),board('AD','40'),board('40','40'),board('0','0',(2,0)),
                      board('3','4',(6,6)),board('0','0',(0,0),(0,1))):
            self.assertIn(observe(state,score)['score_check']['status'],('initial','changed'))
        for score in (board(),board('AD','15'),board('2','1'),[],[{},{}]):
            self.assertEqual(observe(state,score)['score_check']['status'],'rejected')

if __name__=='__main__':
    unittest.main()
