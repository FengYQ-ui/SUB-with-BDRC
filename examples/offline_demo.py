
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())))
"""Synthetic decision demonstration. No research data, network or model required."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / 'implementation'))
from simulation.click.position_rule import decision_score
from simulation.query.response_parser import parse_syntax_only_query

def main():
    scores = [2.2, 1.8, 0.4, 1.8, 3.0]
    selected = [i for i, s in enumerate(scores, 1) if decision_score(s, i, method='WP', gamma=1.25) > 0.4671320486001369]
    info, low = ('uncertain', 'likely')
    assert selected == [1, 2, 5]
    print(json.dumps({'synthetic_example': True, 'research_result': False, 'click_scores': scores, 'predicted_clicks': selected, 'stop_labels': [info, low], 'stop': info == 'likely' or low == 'likely', 'api_called': False}, indent=2))
if __name__ == '__main__':
    main()
