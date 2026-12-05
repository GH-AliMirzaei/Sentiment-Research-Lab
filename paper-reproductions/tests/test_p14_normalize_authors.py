"""Independent tests for explicit author-source mapping, using synthetic fixtures only."""
import csv
import importlib.util
import sys
from datetime import date, timedelta
from pathlib import Path
import pytest

SRC = Path(__file__).resolve().parents[1] / 'scripts' / 'p14_normalize_authors.py'
spec = importlib.util.spec_from_file_location('p14_normalize_authors', SRC)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def make_tables(tmp, bad=None):
    d = tmp / 'agreement';d.mkdir()
    hp = d/'answers_salamanca_transposed.csv'
    lp = d/'answers_salamanca_LLM_transposed.csv'
    dates = ['2024-06-12 00:00:00', '2024-06-13 00:00:00', '2024-06-14 00:00:00']
    with hp.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f);w.writerow(['']+[str(x) for x in range(33)])
        for i in range(100):
            scores = [str(1+(i+j)%5) for j in range(33)]
            if bad == 'score' and i == 0:scores[3]='6'
            w.writerow([f'{i%25+1}. Example sentence {i}']+scores)
    with lp.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f);w.writerow(['']+[str(x) for x in range(24)])
        w.writerow(['Time of test']+[dates[j%3] for j in range(24)])
        w.writerow(['Short name']+[f'LLM_{j//3}' for j in range(24)])
        for i in range(100):
            text = f'{i%25+1}. Example sentence {i}'
            if bad == 'text' and i == 0:text = 'mismatch'
            w.writerow([text]+[str(1+(i+j)%5) for j in range(24)])
    return hp, lp


def test_complete_mapping(tmp_path):
    hp, lp = make_tables(tmp_path)
    out, audit = tmp_path/'out.csv',tmp_path/'audit.json'
    r=module.normalize(hp,lp,out,audit)
    assert r['rows']=={'human':3300,'llm':2400,'total':5700}
    assert r['num_items']==100
    assert len(r['llm_variants'])==8
    assert r['llm_dates_by_round']=={'1':'2024-06-12','2':'2024-06-13','3':'2024-06-14'}
    with out.open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==5700
    assert rows[0]['dimension']=='sentiment'
    assert rows[57*25]['dimension']=='political_leaning'
    assert rows[57*50]['dimension']=='emotional_intensity'
    assert rows[57*75]['dimension']=='sarcasm'
    assert len({r['annotator_id'] for r in rows if r['source']=='human'})==33
    assert {r['round'] for r in rows if r['source']=='llm'}=={'1','2','3'}
    assert len({r['annotator_id'] for r in rows if r['source']=='llm'})==8


@pytest.mark.parametrize('bad', ['score','text'])
def test_source_anomalies_rejected(tmp_path,bad):
    hp,lp=make_tables(tmp_path,bad)
    with pytest.raises(ValueError):
        module.normalize(hp,lp,tmp_path/'out.csv',tmp_path/'audit.json')


def test_missing_tables_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        module.normalize(tmp_path/'no.csv',tmp_path/'no2.csv',tmp_path/'out.csv',tmp_path/'audit.json')


def test_author_data_analyzed(tmp_path):
    hp,lp=make_tables(tmp_path)
    out=tmp_path/'out.csv'
    module.normalize(hp,lp,out,tmp_path/'audit.json')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
    from paperlab.p14_bojic import load_normalized_csv, analyze
    d=analyze(load_normalized_csv(out))
    assert d['annotations']==5700
    assert d['items']==100
    assert d['human_annotators']==33
    assert len(d['llm_models'])==8
    assert set(d['dimensions'])=={'sentiment','political_leaning','emotional_intensity','sarcasm'}
